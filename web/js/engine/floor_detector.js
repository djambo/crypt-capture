// Pure-JS RANSAC + orthogonal least-squares floor plane detector and snap transform.
// Zero external dependencies; imports only ./math3d.js.
//
// Ported from crypt's FloorDetector.js with:
// - Deterministic Mulberry32 PRNG (reproducible runs and tests).
// - Non-finite point filtering and lowest-band height gating (prevents a dense
//   flat ceiling from beating the floor).
// - Centered 3x3 covariance (Jacobi) orthogonal least-squares refinement so
//   tilted floors and arbitrary IMU up hints have zero vertical-residual bias.

import {
  m4Clone,
  m4FromQuatTranslation,
  m4Identity,
  m4Mul,
  m4TransformDir,
  quatFromUnitVectors,
  v3Dot,
  v3IsFinite,
  v3Norm,
} from './math3d.js';

const DEFAULT_SEED = 0x5f3759df;

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Smallest-eigenvalue unit eigenvector of a real symmetric 3x3 matrix via
// cyclic Jacobi rotations. Returns [nx, ny, nz] or null if degenerate.
function smallestEigenvector3x3(cxx, cxy, cxz, cyy, cyz, czz) {
  const A = [
    [cxx, cxy, cxz],
    [cxy, cyy, cyz],
    [cxz, cyz, czz],
  ];
  const V = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  const pairs = [
    [0, 1],
    [0, 2],
    [1, 2],
  ];

  for (let sweep = 0; sweep < 20; sweep++) {
    const off = Math.abs(A[0][1]) + Math.abs(A[0][2]) + Math.abs(A[1][2]);
    const diag = Math.abs(A[0][0]) + Math.abs(A[1][1]) + Math.abs(A[2][2]);
    if (off <= 1e-15 * Math.max(1, diag)) break;

    for (let k = 0; k < 3; k++) {
      const p = pairs[k][0];
      const q = pairs[k][1];
      const apq = A[p][q];
      if (Math.abs(apq) <= 1e-18) continue;
      const app = A[p][p];
      const aqq = A[q][q];
      const tau = (aqq - app) / (2 * apq);
      const t = tau >= 0
        ? 1 / (tau + Math.hypot(1, tau))
        : -1 / (-tau + Math.hypot(1, tau));
      const c = 1 / Math.hypot(1, t);
      const s = t * c;

      A[p][p] = app - t * apq;
      A[q][q] = aqq + t * apq;
      A[p][q] = 0;
      A[q][p] = 0;

      for (let r = 0; r < 3; r++) {
        if (r !== p && r !== q) {
          const arp = A[r][p];
          const arq = A[r][q];
          A[r][p] = A[p][r] = c * arp - s * arq;
          A[r][q] = A[q][r] = s * arp + c * arq;
        }
        const vrp = V[r][p];
        const vrq = V[r][q];
        V[r][p] = c * vrp - s * vrq;
        V[r][q] = s * vrp + c * vrq;
      }
    }
  }

  const evals = [A[0][0], A[1][1], A[2][2]];
  let minIdx = 0;
  if (evals[1] < evals[minIdx]) minIdx = 1;
  if (evals[2] < evals[minIdx]) minIdx = 2;

  // Reject collinear/point-like inlier clouds where the middle eigenvalue vanishes.
  const sorted = evals.slice().sort((x, y) => x - y);
  if (!(sorted[1] > 1e-12) || !Number.isFinite(sorted[2])) return null;

  const vec = [V[0][minIdx], V[1][minIdx], V[2][minIdx]];
  if (!v3IsFinite(vec)) return null;
  return v3Norm(vec, [0, 1, 0]);
}

function fitPlaneToInliers(pts, n, refNormal, refD, threshold, up, minDot) {
  const nx = refNormal[0], ny = refNormal[1], nz = refNormal[2];
  let cx = 0, cy = 0, cz = 0, cnt = 0;
  for (let k = 0; k < n; k++) {
    const j = k * 3;
    const x = pts[j], y = pts[j + 1], z = pts[j + 2];
    if (Math.abs(nx * x + ny * y + nz * z + refD) < threshold) {
      cx += x;
      cy += y;
      cz += z;
      cnt++;
    }
  }
  if (cnt < 3) return null;
  cx /= cnt;
  cy /= cnt;
  cz /= cnt;

  let cxx = 0, cxy = 0, cxz = 0, cyy = 0, cyz = 0, czz = 0;
  for (let k = 0; k < n; k++) {
    const j = k * 3;
    const x = pts[j], y = pts[j + 1], z = pts[j + 2];
    if (Math.abs(nx * x + ny * y + nz * z + refD) < threshold) {
      const dx = x - cx;
      const dy = y - cy;
      const dz = z - cz;
      cxx += dx * dx;
      cxy += dx * dy;
      cxz += dx * dz;
      cyy += dy * dy;
      cyz += dy * dz;
      czz += dz * dz;
    }
  }

  let normal = smallestEigenvector3x3(cxx, cxy, cxz, cyy, cyz, czz);
  if (!normal) return null;
  if (v3Dot(normal, up) < 0) {
    normal = [-normal[0], -normal[1], -normal[2]];
  }
  if (v3Dot(normal, up) < minDot) return null;

  const point = [cx, cy, cz];
  const d = -(normal[0] * cx + normal[1] * cy + normal[2] * cz);
  return { normal, point, d, count: cnt };
}

/**
 * Detect the lowest near-horizontal floor plane in a flat XYZ point buffer.
 *
 * Plane equation: `normal . p + d = 0`, where `normal` is a unit vector oriented
 * so `normal . upHint >= 0`, and `point` is the refined inlier centroid.
 * `inliers` and `total` are measured inside the gated lowest-height candidate band
 * (matching crypt's FloorDetector semantics, so `0 <= inliers <= total`).
 *
 * @param {ArrayLike<number>} positions Packed `[x, y, z, ...]` coordinates (metres).
 * @param {number} [count] Number of 3D points (defaults to `Math.floor(positions.length / 3)`).
 * @param {ArrayLike<number>} [upHint=[0, 1, 0]] Expected upward direction (e.g. negated IMU gravity).
 * @param {object} [opts]
 * @param {number} [opts.iterations=300] RANSAC iterations.
 * @param {number} [opts.threshold=0.03] Inlier half-thickness in metres.
 * @param {number} [opts.maxTiltDeg=40] Maximum allowed angle between plane normal and `upHint`.
 * @param {number} [opts.minInlierFrac=0.2] Minimum inlier fraction within the gated floor band.
 * @param {number} [opts.floorBand=0.35] Height above the detected floor level kept as candidates (m).
 * @param {number} [opts.minPoints=50] Minimum finite points required.
 * @param {number} [opts.maxRansacPoints=8000] Deterministic subsample cap during RANSAC scoring.
 * @param {number} [opts.seed=0x5f3759df] Deterministic PRNG seed.
 * @returns {{ normal: number[], point: number[], d: number, inliers: number, total: number, rms: number } | null}
 */
export function detectFloorPlane(positions, count, upHint = [0, 1, 0], opts = {}) {
  if (!positions || positions.length < 3) return null;
  const {
    iterations = 300,
    threshold = 0.03,
    maxTiltDeg = 40,
    minInlierFrac = 0.2,
    floorBand = 0.35,
    minPoints = 50,
    maxRansacPoints = 8000,
    seed = DEFAULT_SEED,
  } = opts || {};

  const maxCount = Math.floor(positions.length / 3);
  const rawN = count == null ? maxCount : Math.min(Math.max(0, Math.trunc(count)), maxCount);
  if (rawN < minPoints || !(threshold > 0)) return null;

  const up = v3IsFinite(upHint) ? v3Norm(upHint, [0, 1, 0]) : [0, 1, 0];
  const upx = up[0], upy = up[1], upz = up[2];
  const minDot = Math.cos((maxTiltDeg * Math.PI) / 180);

  // Compact finite points and measure height range along `up`.
  const validPts = new Float32Array(rawN * 3);
  const heights = new Float32Array(rawN);
  let vn = 0;
  let hMin = Infinity;
  let hMax = -Infinity;
  for (let k = 0; k < rawN; k++) {
    const j = k * 3;
    const x = positions[j];
    const y = positions[j + 1];
    const z = positions[j + 2];
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
    const o = vn * 3;
    validPts[o] = x;
    validPts[o + 1] = y;
    validPts[o + 2] = z;
    const h = x * upx + y * upy + z * upz;
    heights[vn] = h;
    if (h < hMin) hMin = h;
    if (h > hMax) hMax = h;
    vn++;
  }
  if (vn < minPoints) return null;

  // Histogram heights along `up` to locate the lowest band with real support,
  // ignoring isolated stray outliers below the floor while still catching tilted
  // floors whose points spread across several adjacent thin bins.
  let floorLevel = hMin;
  if (hMax > hMin + 1e-3) {
    const NB = 128;
    const binH = (hMax - hMin) / NB;
    const hist = new Int32Array(NB);
    for (let k = 0; k < vn; k++) {
      let b = Math.floor((heights[k] - hMin) / binH);
      if (b < 0) b = 0;
      else if (b >= NB) b = NB - 1;
      hist[b]++;
    }
    const minSupport = Math.max(10, vn * 0.01);
    const winBins = Math.max(1, Math.min(8, Math.round(0.06 / binH)));
    let winSum = 0;
    for (let b = 0; b < NB; b++) {
      winSum += hist[b];
      if (b >= winBins) winSum -= hist[b - winBins];
      if (hist[b] >= minSupport) {
        floorLevel = hMin + (b + 0.5) * binH;
        break;
      }
      if (winSum >= minSupport) {
        // Anchor at the lowest non-empty bin inside the supporting window.
        let start = Math.max(0, b - winBins + 1);
        while (start < b && hist[start] === 0) start++;
        floorLevel = hMin + (start + 0.5) * binH;
        break;
      }
    }
  }

  const gateLo = floorLevel - threshold * 3;
  const gateHi = floorLevel + floorBand;

  let gpts = validPts;
  let gn = vn;
  {
    let keepCount = 0;
    for (let k = 0; k < vn; k++) {
      const h = heights[k];
      if (h >= gateLo && h <= gateHi) keepCount++;
    }
    if (keepCount >= minPoints) {
      gpts = new Float32Array(keepCount * 3);
      let dst = 0;
      for (let k = 0; k < vn; k++) {
        const h = heights[k];
        if (h >= gateLo && h <= gateHi) {
          const src = k * 3;
          gpts[dst] = validPts[src];
          gpts[dst + 1] = validPts[src + 1];
          gpts[dst + 2] = validPts[src + 2];
          dst += 3;
        }
      }
      gn = keepCount;
    }
  }

  // Deterministic subsample for RANSAC scoring when the candidate band is very large.
  let rpts = gpts;
  let rn = gn;
  if (maxRansacPoints > 0 && gn > maxRansacPoints) {
    rn = maxRansacPoints;
    rpts = new Float32Array(rn * 3);
    const step = gn / rn;
    for (let i = 0; i < rn; i++) {
      const src = Math.min(gn - 1, Math.floor((i + 0.5) * step)) * 3;
      const dst = i * 3;
      rpts[dst] = gpts[src];
      rpts[dst + 1] = gpts[src + 1];
      rpts[dst + 2] = gpts[src + 2];
    }
  }

  const rng = mulberry32(seed);
  const randIdx = () => Math.floor(rng() * rn);

  let bestNormal = null;
  let bestD = 0;
  let bestInliers = 0;

  for (let it = 0; it < iterations; it++) {
    const i0 = randIdx();
    const i1 = randIdx();
    const i2 = randIdx();
    if (i0 === i1 || i1 === i2 || i0 === i2) continue;

    const o0 = i0 * 3, o1 = i1 * 3, o2 = i2 * 3;
    const ax = rpts[o0], ay = rpts[o0 + 1], az = rpts[o0 + 2];
    const abx = rpts[o1] - ax, aby = rpts[o1 + 1] - ay, abz = rpts[o1 + 2] - az;
    const acx = rpts[o2] - ax, acy = rpts[o2 + 1] - ay, acz = rpts[o2 + 2] - az;

    let nx = aby * acz - abz * acy;
    let ny = abz * acx - abx * acz;
    let nz = abx * acy - aby * acx;
    const lenSq = nx * nx + ny * ny + nz * nz;
    if (lenSq < 1e-12) continue;
    const invLen = 1 / Math.sqrt(lenSq);
    nx *= invLen;
    ny *= invLen;
    nz *= invLen;

    let dotUp = nx * upx + ny * upy + nz * upz;
    if (dotUp < 0) {
      nx = -nx;
      ny = -ny;
      nz = -nz;
      dotUp = -dotUp;
    }
    if (dotUp < minDot) continue;

    const d = -(nx * ax + ny * ay + nz * az);
    let inl = 0;
    for (let k = 0; k < rn; k++) {
      const j = k * 3;
      const dist = nx * rpts[j] + ny * rpts[j + 1] + nz * rpts[j + 2] + d;
      if (dist < threshold && dist > -threshold) inl++;
    }
    if (inl > bestInliers) {
      bestInliers = inl;
      bestNormal = [nx, ny, nz];
      bestD = d;
    }
  }

  if (!bestNormal) return null;

  // Check inlier fraction against the full gated candidate band.
  let bandInliers = bestInliers;
  if (rpts !== gpts) {
    bandInliers = 0;
    const nx = bestNormal[0], ny = bestNormal[1], nz = bestNormal[2];
    for (let k = 0; k < gn; k++) {
      const j = k * 3;
      const dist = nx * gpts[j] + ny * gpts[j + 1] + nz * gpts[j + 2] + bestD;
      if (dist < threshold && dist > -threshold) bandInliers++;
    }
  }
  if (bandInliers < gn * minInlierFrac) return null;

  // Orthogonal least-squares refinement on gated inliers, then one pass over
  // all valid points matching that locked floor plane so a tilted floor whose
  // upper edge rises past `floorBand` contributes its full baseline.
  let normal = bestNormal;
  let d = bestD;
  let point = null;

  const ref1 = fitPlaneToInliers(gpts, gn, normal, d, threshold, up, minDot);
  if (ref1) {
    normal = ref1.normal;
    d = ref1.d;
    point = ref1.point;
  }

  const ref2 = fitPlaneToInliers(validPts, vn, normal, d, threshold, up, minDot);
  if (ref2 && ref2.count >= (ref1 ? ref1.count : bandInliers)) {
    normal = ref2.normal;
    d = ref2.d;
    point = ref2.point;
  }

  // Compute final inlier count (inside the gated band) and RMS orthogonal residual.
  const nx = normal[0], ny = normal[1], nz = normal[2];
  let inliers = 0;
  let sumSq = 0;
  let cx = 0, cy = 0, cz = 0;
  for (let k = 0; k < gn; k++) {
    const j = k * 3;
    const x = gpts[j], y = gpts[j + 1], z = gpts[j + 2];
    const dist = nx * x + ny * y + nz * z + d;
    if (dist < threshold && dist > -threshold) {
      inliers++;
      sumSq += dist * dist;
      cx += x;
      cy += y;
      cz += z;
    }
  }
  if (inliers < Math.max(3, gn * minInlierFrac)) return null;

  if (!point) {
    point = [cx / inliers, cy / inliers, cz / inliers];
    d = -(nx * point[0] + ny * point[1] + nz * point[2]);
  }

  return {
    normal,
    point,
    d,
    inliers,
    total: gn,
    rms: Math.sqrt(sumSq / inliers),
  };
}

/**
 * Fit a floor plane passing near a user-picked 3D `seedPoint` without IMU tilt
 * gating. Searches expanding spherical neighborhoods (`radii`), runs
 * deterministic RANSAC requiring `|n . seedPoint + d| <= seedTol`, refines with
 * orthogonal least squares locally and across the full cloud, and orients the
 * normal toward `cameraOrigin` (falling back to `upHint`).
 *
 * @param {ArrayLike<number>} positions Packed `[x, y, z, ...]` coordinates (metres).
 * @param {number} [count] Number of 3D points.
 * @param {ArrayLike<number>} seedPoint Picked 3D point `[x, y, z]` in the same frame.
 * @param {object} [opts]
 * @returns {{ normal: number[], point: number[], d: number, inliers: number, total: number, rms: number } | null}
 */
export function detectFloorPlaneAtSeed(positions, count, seedPoint, opts = {}) {
  if (!positions || positions.length < 9 || !v3IsFinite(seedPoint)) return null;
  const {
    cameraOrigin = null,
    upHint = [0, 1, 0],
    radii = [0.45, 0.85],
    threshold = 0.025,
    seedTol = 0.05,
    minLocalInliers = 25,
    minInliers = 80,
    minLocalFrac = 0.2,
    iterations = 250,
    maxRansacPoints = 4000,
    seed = DEFAULT_SEED,
  } = opts || {};

  const maxCount = Math.floor(positions.length / 3);
  const rawN = count == null ? maxCount : Math.min(Math.max(0, Math.trunc(count)), maxCount);
  if (rawN < Math.max(3, minLocalInliers) || !(threshold > 0) || !(seedTol > 0)) return null;

  const validPts = new Float32Array(rawN * 3);
  let vn = 0;
  for (let k = 0; k < rawN; k++) {
    const j = k * 3;
    const x = positions[j];
    const y = positions[j + 1];
    const z = positions[j + 2];
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
    const o = vn * 3;
    validPts[o] = x;
    validPts[o + 1] = y;
    validPts[o + 2] = z;
    vn++;
  }
  if (vn < Math.max(3, minInliers, minLocalInliers)) return null;

  const sx = seedPoint[0], sy = seedPoint[1], sz = seedPoint[2];
  const hasCam = v3IsFinite(cameraOrigin);
  const fallbackUp = v3IsFinite(upHint) ? v3Norm(upHint, [0, 1, 0]) : [0, 1, 0];
  const maxRefinedSeedDist = seedTol * 1.5;

  const orientNormal = (n, pt) => {
    if (hasCam) {
      const dotCam =
        n[0] * (cameraOrigin[0] - pt[0]) +
        n[1] * (cameraOrigin[1] - pt[1]) +
        n[2] * (cameraOrigin[2] - pt[2]);
      if (Math.abs(dotCam) > 1e-6) {
        return dotCam < 0 ? [-n[0], -n[1], -n[2]] : n;
      }
    }
    return v3Dot(n, fallbackUp) < 0 ? [-n[0], -n[1], -n[2]] : n;
  };

  const radiusList = Array.isArray(radii) && radii.length > 0 ? radii : [0.45, 0.85];
  for (let ri = 0; ri < radiusList.length; ri++) {
    const radius = Number(radiusList[ri]);
    if (!(radius > 0)) continue;
    const r2 = radius * radius;

    let ln = 0;
    for (let k = 0; k < vn; k++) {
      const j = k * 3;
      const dx = validPts[j] - sx;
      const dy = validPts[j + 1] - sy;
      const dz = validPts[j + 2] - sz;
      if (dx * dx + dy * dy + dz * dz <= r2) ln++;
    }
    if (ln < Math.max(3, minLocalInliers)) continue;

    const localPts = new Float32Array(ln * 3);
    let dst = 0;
    for (let k = 0; k < vn; k++) {
      const j = k * 3;
      const x = validPts[j], y = validPts[j + 1], z = validPts[j + 2];
      const dx = x - sx, dy = y - sy, dz = z - sz;
      if (dx * dx + dy * dy + dz * dz <= r2) {
        localPts[dst] = x;
        localPts[dst + 1] = y;
        localPts[dst + 2] = z;
        dst += 3;
      }
    }

    let rpts = localPts;
    let rn = ln;
    if (maxRansacPoints > 0 && ln > maxRansacPoints) {
      rn = maxRansacPoints;
      rpts = new Float32Array(rn * 3);
      const step = ln / rn;
      for (let i = 0; i < rn; i++) {
        const src = Math.min(ln - 1, Math.floor((i + 0.5) * step)) * 3;
        const o = i * 3;
        rpts[o] = localPts[src];
        rpts[o + 1] = localPts[src + 1];
        rpts[o + 2] = localPts[src + 2];
      }
    }

    const rng = mulberry32((seed + ri * 0x9e3779b9) >>> 0);
    const randIdx = () => Math.floor(rng() * rn);
    let bestNormal = null;
    let bestD = 0;
    let bestInliers = 0;

    for (let it = 0; it < iterations; it++) {
      const i0 = randIdx();
      const i1 = randIdx();
      const i2 = randIdx();
      if (i0 === i1 || i1 === i2 || i0 === i2) continue;

      const o0 = i0 * 3, o1 = i1 * 3, o2 = i2 * 3;
      const ax = rpts[o0], ay = rpts[o0 + 1], az = rpts[o0 + 2];
      const abx = rpts[o1] - ax, aby = rpts[o1 + 1] - ay, abz = rpts[o1 + 2] - az;
      const acx = rpts[o2] - ax, acy = rpts[o2 + 1] - ay, acz = rpts[o2 + 2] - az;

      let nx = aby * acz - abz * acy;
      let ny = abz * acx - abx * acz;
      let nz = abx * acy - aby * acx;
      const lenSq = nx * nx + ny * ny + nz * nz;
      if (lenSq < 1e-12) continue;
      const invLen = 1 / Math.sqrt(lenSq);
      nx *= invLen;
      ny *= invLen;
      nz *= invLen;

      const d = -(nx * ax + ny * ay + nz * az);
      if (Math.abs(nx * sx + ny * sy + nz * sz + d) > seedTol) continue;

      let inl = 0;
      for (let k = 0; k < rn; k++) {
        const j = k * 3;
        const dist = nx * rpts[j] + ny * rpts[j + 1] + nz * rpts[j + 2] + d;
        if (dist < threshold && dist > -threshold) inl++;
      }
      if (inl > bestInliers) {
        bestInliers = inl;
        bestNormal = [nx, ny, nz];
        bestD = d;
      }
    }

    if (!bestNormal) continue;

    let localInliers = bestInliers;
    if (rpts !== localPts) {
      localInliers = 0;
      const nx = bestNormal[0], ny = bestNormal[1], nz = bestNormal[2];
      for (let k = 0; k < ln; k++) {
        const j = k * 3;
        const dist = nx * localPts[j] + ny * localPts[j + 1] + nz * localPts[j + 2] + bestD;
        if (dist < threshold && dist > -threshold) localInliers++;
      }
    }
    if (localInliers < Math.max(minLocalInliers, ln * minLocalFrac)) continue;

    let normal = bestNormal;
    let d = bestD;
    let point = null;
    let prevCount = localInliers;

    const refLocal = fitPlaneToInliers(localPts, ln, normal, d, threshold, normal, -2);
    if (refLocal && Math.abs(refLocal.normal[0] * sx + refLocal.normal[1] * sy + refLocal.normal[2] * sz + refLocal.d) <= maxRefinedSeedDist) {
      normal = refLocal.normal;
      d = refLocal.d;
      point = refLocal.point;
      prevCount = refLocal.count;
    }

    for (let pass = 0; pass < 2; pass++) {
      const refFull = fitPlaneToInliers(validPts, vn, normal, d, threshold, normal, -2);
      if (!refFull || refFull.count < prevCount) break;
      if (Math.abs(refFull.normal[0] * sx + refFull.normal[1] * sy + refFull.normal[2] * sz + refFull.d) > maxRefinedSeedDist) {
        break;
      }
      normal = refFull.normal;
      d = refFull.d;
      point = refFull.point;
      prevCount = refFull.count;
    }

    let inliers = 0;
    let sumSq = 0;
    let cx = 0, cy = 0, cz = 0;
    for (let k = 0; k < vn; k++) {
      const j = k * 3;
      const x = validPts[j], y = validPts[j + 1], z = validPts[j + 2];
      const dist = normal[0] * x + normal[1] * y + normal[2] * z + d;
      if (dist < threshold && dist > -threshold) {
        inliers++;
        sumSq += dist * dist;
        cx += x;
        cy += y;
        cz += z;
      }
    }
    if (inliers < Math.max(3, minInliers)) continue;
    if (!point) {
      point = [cx / inliers, cy / inliers, cz / inliers];
    }
    normal = orientNormal(normal, point);
    d = -(normal[0] * point[0] + normal[1] * point[1] + normal[2] * point[2]);
    if (Math.abs(normal[0] * sx + normal[1] * sy + normal[2] * sz + d) > maxRefinedSeedDist) {
      continue;
    }

    return {
      normal,
      point,
      d,
      inliers,
      total: vn,
      rms: Math.sqrt(sumSq / inliers),
    };
  }

  return null;
}

/**
 * Compute an updated rigid `captureMat` (`p_cap -> p_world`) that snaps a
 * **world-space** floor plane (detected on points already transformed by
 * `currentCaptureMat`, or raw `p_cap` points when `currentCaptureMat` is null)
 * onto the horizontal plane `y = targetFloorY`.
 *
 * Rotates `plane.normal` onto `[0, 1, 0]` about `plane.point` using the
 * shortest-arc quaternion, then shifts along `Y` so `plane.point.y` lands on
 * `targetFloorY` (preserving `plane.point.x` and `plane.point.z`).
 *
 * @param {{ normal: ArrayLike<number>, point: ArrayLike<number> }} plane World-space floor plane.
 * @param {Float32Array | null} [currentCaptureMat=null] Existing `p_cap -> p_world` mat4.
 * @param {number} [targetFloorY=0] Desired world-space floor elevation (metres).
 * @returns {Float32Array} Column-major 4x4 rigid transform `C * currentCaptureMat`.
 */
export function computeFloorSnapTransform(plane, currentCaptureMat = null, targetFloorY = 0) {
  const base = currentCaptureMat ? m4Clone(currentCaptureMat) : m4Identity();
  if (!plane || !v3IsFinite(plane.normal) || !v3IsFinite(plane.point) || !Number.isFinite(targetFloorY)) {
    return base;
  }
  const n = v3Norm(plane.normal, [0, 1, 0]);
  const c = plane.point;
  // For an upside-down floor (normal near -Y), roll 180 deg around Z so -Z stays forward.
  const q = n[1] < -1 + 1e-6 ? [0, -n[2], n[1], 0] : quatFromUnitVectors(n, [0, 1, 0]);
  const rot = m4FromQuatTranslation(q, [0, 0, 0]);
  // C(p) = R * (p - c) + [c.x, targetFloorY, c.z] = R * p + ([c.x, targetFloorY, c.z] - R * c)
  const rc = m4TransformDir(rot, c);
  rot[12] = c[0] - rc[0];
  rot[13] = targetFloorY - rc[1];
  rot[14] = c[2] - rc[2];
  return currentCaptureMat ? m4Mul(rot, base) : rot;
}
