// Pure WebGL2 HDR instanced-cube voxel renderer with an epoch-stamped
// open-addressing hash quantizer (zero per-frame table clear, deterministic,
// growable with a hard cap and bounded probing).

import {
  createDynamicBuffer,
  deleteDynamicBuffer,
  uploadDynamicBuffer,
} from '../gl_utils.js';
import {
  COLOR_MODE_GLSL,
  COLOR_MODE_MAP,
  COMMON_MATH,
  DIRECT_OUT_GLSL,
  HEADER,
  LIGHTING_GLSL,
  bindDirectOutputUniforms,
  bindLightingUniforms,
} from '../shader_common.js';
import {
  DEFAULT_RENDER_OPTIONS,
  IDENTITY_M4,
  SURFACE_COLOR_GLSL,
  captureDrawState,
  getCachedProgram,
  getDepthRampRange,
  resolveSensorColorLin,
  restoreDrawState,
} from './frame_geom.js';

export const MAX_VOXELS_DEFAULT = 524288;
const MAX_COORD_CELL = 0x3fffffff; // +-1,073,741,823 cells; fits cleanly in Int32 without overflow

export const VOXEL_VS = `${HEADER}
${COMMON_MATH}

layout(location = 0) in vec3 aCorner;       // unit cube vertex in [-0.5, 0.5]^3
layout(location = 1) in vec3 aFaceNormal;   // unit cube outward normal
layout(location = 2) in vec3 aVoxCenter;    // per-instance cell center in p_cap (m)
layout(location = 3) in vec3 aVoxRgb;       // per-instance mean sRGB (uint8 norm)
layout(location = 4) in vec3 aVoxSensorRgb; // per-instance mean sensor sRGB (uint8 norm)
layout(location = 5) in vec2 aVoxMeta;      // per-instance (depthM, ir16)

uniform mat4 uCaptureMat;
uniform mat4 uViewProj;
uniform vec3 uWorldOffset;        // shellSeparation offset in scene world space
uniform vec3 uSensorColor;        // linear HDR fallback when uUseInstSensorColor < 0.5
uniform vec3 uSensorOrigin;       // fallback origin for depth mode when aVoxMeta.x <= 0
uniform float uUseInstSensorColor;
uniform float uVoxelSize;
uniform float uVoxelFill;
uniform float uFaceShade;

out vec3 vWorldPos;
out vec3 vWorldNormal;
out vec3 vRgb;
out vec3 vSensorCol;
out vec3 vMeta; // x=faceShade, y=zMeters, z=ir16

void main() {
  float drawSize = max(uVoxelSize, 1e-4) * max(uVoxelFill, 0.05);
  vec3 pCap = aVoxCenter + aCorner * drawSize;
  vec3 pWorld = (uCaptureMat * vec4(pCap, 1.0)).xyz + uWorldOffset;
  vec3 nWorld = safeNormalize(mat3(uCaptureMat) * aFaceNormal, vec3(0.0, 1.0, 0.0));

  // Subtle world-oriented per-face shade so cubes read as crisp facets on flat-lit photos.
  float voxB = 0.78 + 0.22 * nWorld.y + 0.06 * nWorld.x - 0.04 * nWorld.z;
  float faceShade = mix(1.0, clamp(voxB, 0.0, 1.0), clamp(uFaceShade, 0.0, 1.0));

  float zMeters = (aVoxMeta.x > 0.0) ? aVoxMeta.x : length(pWorld - uSensorOrigin);

  gl_Position = uViewProj * vec4(pWorld, 1.0);
  vWorldPos = pWorld;
  vWorldNormal = nWorld;
  vRgb = srgbToLinear(aVoxRgb);
  vSensorCol = (uUseInstSensorColor > 0.5) ? srgbToLinear(aVoxSensorRgb) : uSensorColor;
  vMeta = vec3(faceShade, zMeters, aVoxMeta.y);
}
`;

export const VOXEL_FS = `${HEADER}
${COMMON_MATH}
${COLOR_MODE_GLSL}
${LIGHTING_GLSL}
${SURFACE_COLOR_GLSL}
${DIRECT_OUT_GLSL}

uniform vec3 uCamPos;
uniform int uColorMode;
uniform float uHasIr16;
uniform float uTime;
uniform vec2 uDepthRangeM;

in vec3 vWorldPos;
in vec3 vWorldNormal;
in vec3 vRgb;
in vec3 vSensorCol;
in vec3 vMeta;

out vec4 fragColor;

void main() {
  vec3 V = safeNormalize(uCamPos - vWorldPos, vec3(0.0, 0.0, 1.0));
  vec3 nrm = safeNormalize(vWorldNormal, V);
  vec3 Lkey = safeNormalize(vec3(0.45, 0.78, 0.44), vec3(0.0, 1.0, 0.0));
  float ndotl = clamp(dot(nrm, Lkey), 0.0, 1.0);
  float faceShade = vMeta.x;

  vec3 baseRgb = (uColorMode == 2) ? (vRgb * faceShade) : vRgb;
  vec3 col = evalSurfaceColor(
    uColorMode,
    baseRgb,
    vSensorCol,
    vWorldPos,
    nrm,
    V,
    vMeta.y,
    uDepthRangeM,
    vMeta.z,
    uHasIr16,
    uTime,
    ndotl
  );
  if (uColorMode != 2) {
    col *= faceShade;
  }

  fragColor = vec4(encodeSceneColor(col), 1.0);
}
`;

// ---------------------------------------------------------------------------
// Unit cube geometry (24 vertices, 36 CCW outward indices, 6 floats/vertex)
// ---------------------------------------------------------------------------

const CUBE_VERTS = new Float32Array([
  // +Z
  -0.5, -0.5,  0.5,  0,  0,  1,
   0.5, -0.5,  0.5,  0,  0,  1,
   0.5,  0.5,  0.5,  0,  0,  1,
  -0.5,  0.5,  0.5,  0,  0,  1,
  // -Z
   0.5, -0.5, -0.5,  0,  0, -1,
  -0.5, -0.5, -0.5,  0,  0, -1,
  -0.5,  0.5, -0.5,  0,  0, -1,
   0.5,  0.5, -0.5,  0,  0, -1,
  // +X
   0.5, -0.5,  0.5,  1,  0,  0,
   0.5, -0.5, -0.5,  1,  0,  0,
   0.5,  0.5, -0.5,  1,  0,  0,
   0.5,  0.5,  0.5,  1,  0,  0,
  // -X
  -0.5, -0.5, -0.5, -1,  0,  0,
  -0.5, -0.5,  0.5, -1,  0,  0,
  -0.5,  0.5,  0.5, -1,  0,  0,
  -0.5,  0.5, -0.5, -1,  0,  0,
  // +Y
  -0.5,  0.5,  0.5,  0,  1,  0,
   0.5,  0.5,  0.5,  0,  1,  0,
   0.5,  0.5, -0.5,  0,  1,  0,
  -0.5,  0.5, -0.5,  0,  1,  0,
  // -Y
  -0.5, -0.5, -0.5,  0, -1,  0,
   0.5, -0.5, -0.5,  0, -1,  0,
   0.5, -0.5,  0.5,  0, -1,  0,
  -0.5, -0.5,  0.5,  0, -1,  0,
]);

const CUBE_INDICES = (() => {
  const idx = new Uint16Array(36);
  for (let f = 0; f < 6; f++) {
    const b = f * 4;
    const o = f * 6;
    idx[o] = b; idx[o + 1] = b + 1; idx[o + 2] = b + 2;
    idx[o + 3] = b; idx[o + 4] = b + 2; idx[o + 5] = b + 3;
  }
  return idx;
})();

// ---------------------------------------------------------------------------
// Epoch-stamped open-addressing hash voxelizer (pure JS)
// ---------------------------------------------------------------------------

function nextPow2(n) {
  let p = 16;
  while (p < n) p *= 2;
  return p;
}

function hashCell(ix, iy, iz, mask) {
  return (
    Math.imul(ix, 73856093) ^
    Math.imul(iy, 19349663) ^
    Math.imul(iz, 83492791)
  ) & mask;
}

function initScratchArrays(s, cap, withMeta) {
  const tableSize = nextPow2(cap * 2); // load factor <= 0.5
  s.cap = cap;
  s.tableSize = tableSize;
  s.epoch = 0;
  s.keyX = new Int32Array(tableSize);
  s.keyY = new Int32Array(tableSize);
  s.keyZ = new Int32Array(tableSize);
  s.vals = new Int32Array(tableSize);
  s.stamps = new Uint32Array(tableSize);
  s.centers = new Float32Array(cap * 3);
  s.colorOut = new Uint8Array(cap * 3);
  s.sum = new Uint32Array(cap * 3);
  s.num = new Uint32Array(cap);
  if (withMeta) {
    s.sensorSum = new Uint32Array(cap * 3);
    s.sensorOut = new Uint8Array(cap * 3);
    s.depthSum = new Float64Array(cap);
    s.irSum = new Float64Array(cap);
    s.irNum = new Uint32Array(cap);
    s.metaOut = new Float32Array(cap * 2);
  }
}

function ensureMetaArrays(s) {
  if (s.sensorSum && s.sensorSum.length >= s.cap * 3) return;
  const cap = s.cap;
  s.sensorSum = new Uint32Array(cap * 3);
  s.sensorOut = new Uint8Array(cap * 3);
  s.depthSum = new Float64Array(cap);
  s.irSum = new Float64Array(cap);
  s.irNum = new Uint32Array(cap);
  s.metaOut = new Float32Array(cap * 2);
}

function growScratch(s, activeCount, withMeta) {
  if (s.cap >= s.maxVoxels) return false;
  const newCap = Math.min(s.maxVoxels, Math.max(s.cap * 2, 64));
  if (newCap <= s.cap) return false;

  const oldEpoch = s.epoch;
  const oldStamps = s.stamps;
  const oldKeyX = s.keyX;
  const oldKeyY = s.keyY;
  const oldKeyZ = s.keyZ;
  const oldVals = s.vals;
  const oldCenters = s.centers;
  const oldSum = s.sum;
  const oldNum = s.num;
  const oldSensorSum = s.sensorSum;
  const oldDepthSum = s.depthSum;
  const oldIrSum = s.irSum;
  const oldIrNum = s.irNum;

  initScratchArrays(s, newCap, withMeta);
  s.epoch = 1;
  const mask = s.tableSize - 1;
  const newStamps = s.stamps;
  const newKeyX = s.keyX;
  const newKeyY = s.keyY;
  const newKeyZ = s.keyZ;
  const newVals = s.vals;

  for (let i = 0; i < oldStamps.length; i++) {
    if (oldStamps[i] !== oldEpoch) continue;
    const ix = oldKeyX[i], iy = oldKeyY[i], iz = oldKeyZ[i];
    let h = hashCell(ix, iy, iz, mask);
    for (let p = 0; p < s.tableSize; p++) {
      if (newStamps[h] !== 1) {
        newStamps[h] = 1;
        newKeyX[h] = ix;
        newKeyY[h] = iy;
        newKeyZ[h] = iz;
        newVals[h] = oldVals[i];
        break;
      }
      h = (h + 1) & mask;
    }
  }

  s.centers.set(oldCenters.subarray(0, activeCount * 3));
  s.sum.set(oldSum.subarray(0, activeCount * 3));
  s.num.set(oldNum.subarray(0, activeCount));
  if (withMeta && oldSensorSum) {
    s.sensorSum.set(oldSensorSum.subarray(0, activeCount * 3));
    s.depthSum.set(oldDepthSum.subarray(0, activeCount));
    s.irSum.set(oldIrSum.subarray(0, activeCount));
    s.irNum.set(oldIrNum.subarray(0, activeCount));
  }
  return true;
}

export function createVoxelScratch(initialCap = 4096, maxVoxels = MAX_VOXELS_DEFAULT) {
  const maxV = Math.max(1, maxVoxels | 0);
  const cap = Math.min(maxV, Math.max(16, initialCap | 0));
  const s = { maxVoxels: maxV };
  initScratchArrays(s, cap, false);
  return s;
}

export const makeVoxelScratch = createVoxelScratch;

function prepareScratch(scratch, hintCount, withMeta) {
  let s = scratch;
  if (!s) {
    const init = Math.min(MAX_VOXELS_DEFAULT, Math.max(64, Math.min(hintCount, 32768)));
    s = createVoxelScratch(init, MAX_VOXELS_DEFAULT);
  } else if (!s.stamps || !s.keyX) {
    const maxV = s.maxVoxels > 0 ? (s.maxVoxels | 0) : MAX_VOXELS_DEFAULT;
    s.maxVoxels = maxV;
    const init = Math.min(maxV, Math.max(64, Math.min(hintCount, 32768)));
    initScratchArrays(s, init, withMeta);
  }
  if (withMeta) ensureMetaArrays(s);
  s.epoch = (s.epoch + 1) >>> 0;
  if (s.epoch === 0) {
    s.stamps.fill(0);
    s.epoch = 1;
  }
  return s;
}

function insertBatchIntoScratch(s, nStart, batch, voxelSize, inv, withMeta) {
  const { positions, rgb, count } = batch;
  if (!positions || !(count > 0)) return nStart;
  const limit = Math.min(count | 0, (positions.length / 3) | 0);
  const hasRgb = Boolean(rgb && rgb.length >= limit * 3);
  const sCol = withMeta && batch.sensorSrgb ? batch.sensorSrgb : null;
  const sr = sCol ? sCol[0] : 255;
  const sg = sCol ? sCol[1] : 255;
  const sb = sCol ? sCol[2] : 255;
  const depthM = (withMeta && batch.depthM && batch.depthM.length >= limit) ? batch.depthM : null;
  const ir16 = (withMeta && batch.ir16 && batch.ir16.length >= limit) ? batch.ir16 : null;

  let n = nStart;
  let epoch = s.epoch;
  let tableSize = s.tableSize;
  let mask = tableSize - 1;
  let stamps = s.stamps;
  let keyX = s.keyX, keyY = s.keyY, keyZ = s.keyZ;
  let vals = s.vals;
  let centers = s.centers;
  let sum = s.sum;
  let num = s.num;

  for (let i = 0; i < limit; i++) {
    const i3 = i * 3;
    const x = positions[i3];
    const y = positions[i3 + 1];
    const z = positions[i3 + 2];
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;

    const fx = Math.floor(x * inv);
    const fy = Math.floor(y * inv);
    const fz = Math.floor(z * inv);
    if (
      fx < -MAX_COORD_CELL || fx > MAX_COORD_CELL ||
      fy < -MAX_COORD_CELL || fy > MAX_COORD_CELL ||
      fz < -MAX_COORD_CELL || fz > MAX_COORD_CELL
    ) {
      continue;
    }
    const ix = fx | 0;
    const iy = fy | 0;
    const iz = fz | 0;

    let h = hashCell(ix, iy, iz, mask);
    let v = -1;
    for (let probe = 0; probe < tableSize; probe++) {
      if (stamps[h] !== epoch) {
        if (n >= s.cap) {
          if (!growScratch(s, n, withMeta)) break;
          epoch = s.epoch;
          tableSize = s.tableSize;
          mask = tableSize - 1;
          stamps = s.stamps;
          keyX = s.keyX; keyY = s.keyY; keyZ = s.keyZ;
          vals = s.vals;
          centers = s.centers;
          sum = s.sum;
          num = s.num;
          h = hashCell(ix, iy, iz, mask);
          probe = -1;
          continue;
        }
        stamps[h] = epoch;
        keyX[h] = ix;
        keyY[h] = iy;
        keyZ[h] = iz;
        v = n++;
        vals[h] = v;
        const v3 = v * 3;
        centers[v3] = (ix + 0.5) * voxelSize;
        centers[v3 + 1] = (iy + 0.5) * voxelSize;
        centers[v3 + 2] = (iz + 0.5) * voxelSize;
        sum[v3] = 0;
        sum[v3 + 1] = 0;
        sum[v3 + 2] = 0;
        num[v] = 0;
        if (withMeta) {
          s.sensorSum[v3] = 0;
          s.sensorSum[v3 + 1] = 0;
          s.sensorSum[v3 + 2] = 0;
          s.depthSum[v] = 0;
          s.irSum[v] = 0;
          s.irNum[v] = 0;
        }
        break;
      }
      if (keyX[h] === ix && keyY[h] === iy && keyZ[h] === iz) {
        v = vals[h];
        break;
      }
      h = (h + 1) & mask;
    }

    if (v < 0) continue;
    num[v]++;
    const v3 = v * 3;
    if (hasRgb) {
      sum[v3] += rgb[i3];
      sum[v3 + 1] += rgb[i3 + 1];
      sum[v3 + 2] += rgb[i3 + 2];
    } else {
      sum[v3] += 255;
      sum[v3 + 1] += 255;
      sum[v3 + 2] += 255;
    }
    if (withMeta) {
      s.sensorSum[v3] += sr;
      s.sensorSum[v3 + 1] += sg;
      s.sensorSum[v3 + 2] += sb;
      if (depthM) s.depthSum[v] += depthM[i];
      if (ir16) {
        s.irSum[v] += ir16[i];
        s.irNum[v]++;
      }
    }
  }

  return n;
}

/**
 * Quantize `count` 3D points into an origin-anchored lattice of cell size `voxelSize` (m).
 * Returns `{ centers, rgb, count, scratch }` where `centers` (Float32Array) and `rgb`
 * (Uint8Array, mean sRGB per cell, 255 when `rgb` is null) are views into `scratch`.
 */
export function voxelizePoints(positions, rgb, count, voxelSize, scratch = null) {
  if (!positions || !(count > 0) || !(voxelSize > 0) || !Number.isFinite(voxelSize)) {
    return {
      centers: new Float32Array(0),
      rgb: new Uint8Array(0),
      count: 0,
      scratch: scratch || null,
    };
  }
  const s = prepareScratch(scratch, count | 0, false);
  const n = insertBatchIntoScratch(s, 0, { positions, rgb, count }, voxelSize, 1 / voxelSize, false);
  const { sum, num, colorOut } = s;
  for (let v = 0; v < n; v++) {
    const c = num[v] || 1;
    const v3 = v * 3;
    colorOut[v3] = Math.min(255, (sum[v3] / c + 0.5) | 0);
    colorOut[v3 + 1] = Math.min(255, (sum[v3 + 1] / c + 0.5) | 0);
    colorOut[v3 + 2] = Math.min(255, (sum[v3 + 2] / c + 0.5) | 0);
  }
  return {
    centers: s.centers.subarray(0, n * 3),
    rgb: colorOut.subarray(0, n * 3),
    count: n,
    scratch: s,
  };
}

/**
 * Merge multiple sensor batches into ONE shared voxel lattice in a single pass.
 * Each batch: `{ positions, rgb, count, sensorSrgb?, depthM?, ir16? }`.
 */
export function voxelizeBatches(batches, voxelSize, scratch = null) {
  if (!batches || batches.length === 0 || !(voxelSize > 0) || !Number.isFinite(voxelSize)) {
    return {
      centers: new Float32Array(0),
      rgb: new Uint8Array(0),
      sensorRgb: new Uint8Array(0),
      meta: new Float32Array(0),
      hasIr16: false,
      count: 0,
      scratch: scratch || null,
    };
  }
  let totalHint = 0;
  let hasIr16 = false;
  for (let i = 0; i < batches.length; i++) {
    const b = batches[i];
    if (b && b.count > 0) {
      totalHint += b.count | 0;
      if (b.ir16 && b.ir16.length >= b.count) hasIr16 = true;
    }
  }
  if (totalHint <= 0) {
    return {
      centers: new Float32Array(0),
      rgb: new Uint8Array(0),
      sensorRgb: new Uint8Array(0),
      meta: new Float32Array(0),
      hasIr16: false,
      count: 0,
      scratch: scratch || null,
    };
  }

  const s = prepareScratch(scratch, totalHint, true);
  const inv = 1 / voxelSize;
  let n = 0;
  for (let i = 0; i < batches.length; i++) {
    if (batches[i] && batches[i].count > 0) {
      n = insertBatchIntoScratch(s, n, batches[i], voxelSize, inv, true);
    }
  }

  const { sum, num, colorOut, sensorSum, sensorOut, depthSum, irSum, irNum, metaOut } = s;
  for (let v = 0; v < n; v++) {
    const c = num[v] || 1;
    const v3 = v * 3;
    colorOut[v3] = Math.min(255, (sum[v3] / c + 0.5) | 0);
    colorOut[v3 + 1] = Math.min(255, (sum[v3 + 1] / c + 0.5) | 0);
    colorOut[v3 + 2] = Math.min(255, (sum[v3 + 2] / c + 0.5) | 0);
    sensorOut[v3] = Math.min(255, (sensorSum[v3] / c + 0.5) | 0);
    sensorOut[v3 + 1] = Math.min(255, (sensorSum[v3 + 1] / c + 0.5) | 0);
    sensorOut[v3 + 2] = Math.min(255, (sensorSum[v3 + 2] / c + 0.5) | 0);
    const v2 = v * 2;
    metaOut[v2] = depthSum[v] / c;
    metaOut[v2 + 1] = irNum[v] > 0 ? irSum[v] / irNum[v] : 0;
  }

  return {
    centers: s.centers.subarray(0, n * 3),
    rgb: colorOut.subarray(0, n * 3),
    sensorRgb: sensorOut.subarray(0, n * 3),
    meta: metaOut.subarray(0, n * 2),
    hasIr16,
    count: n,
    scratch: s,
  };
}

// ---------------------------------------------------------------------------
// VoxelRenderer (instanced unit cubes)
// ---------------------------------------------------------------------------

const PROG_KEY = 'crypt_voxels_v1';

export class VoxelRenderer {
  constructor(gl, { maxVoxels = MAX_VOXELS_DEFAULT } = {}) {
    this.gl = gl;
    this.maxVoxels = maxVoxels;
    this.voxelCount = 0;
    this.voxelSize = 0.012;
    this.hasInstSensorColor = false;
    this.hasMeta = false;
    this.hasIr16 = false;
    this.isDemo = false;
    this._syncKey = null;
    this._scratch = createVoxelScratch(4096, maxVoxels);

    this.cubeVbo = gl.createBuffer();
    this.cubeIbo = gl.createBuffer();
    this.bufs = {
      centers: createDynamicBuffer(gl),
      rgb: createDynamicBuffer(gl),
      sensorRgb: createDynamicBuffer(gl),
      meta: createDynamicBuffer(gl),
    };

    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.cubeVbo);
    gl.bufferData(gl.ARRAY_BUFFER, CUBE_VERTS, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.cubeIbo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, CUBE_INDICES, gl.STATIC_DRAW);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.bufs.centers.buf);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(2, 1);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.bufs.rgb.buf);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 3, gl.UNSIGNED_BYTE, true, 0, 0);
    gl.vertexAttribDivisor(3, 1);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.bufs.sensorRgb.buf);
    gl.disableVertexAttribArray(4);
    gl.vertexAttribPointer(4, 3, gl.UNSIGNED_BYTE, true, 0, 0);
    gl.vertexAttribDivisor(4, 1);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.bufs.meta.buf);
    gl.disableVertexAttribArray(5);
    gl.vertexAttribPointer(5, 2, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(5, 1);

    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }

  uploadPoints(positions, rgb, count, voxelSize, syncKey = null) {
    if (syncKey !== null && this._syncKey === syncKey) return this.voxelCount;
    const size = Math.max(0.001, voxelSize || 0.012);
    this.voxelSize = size;
    const res = voxelizePoints(positions, rgb, count, size, this._scratch);
    this.voxelCount = res.count;
    this.hasInstSensorColor = false;
    this.hasMeta = false;
    this.hasIr16 = false;
    this._syncKey = syncKey;
    if (res.count <= 0) return 0;

    const gl = this.gl;
    gl.bindVertexArray(this.vao);
    uploadDynamicBuffer(gl, this.bufs.centers, res.centers);
    uploadDynamicBuffer(gl, this.bufs.rgb, res.rgb);
    gl.disableVertexAttribArray(4);
    gl.disableVertexAttribArray(5);
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    return res.count;
  }

  uploadBatches(batches, voxelSize, { syncKey = null, isDemo = false, useInstSensorColor = true } = {}) {
    if (syncKey !== null && this._syncKey === syncKey) return this.voxelCount;
    const size = Math.max(0.001, voxelSize || 0.012);
    this.voxelSize = size;
    this.isDemo = Boolean(isDemo);
    const res = voxelizeBatches(batches, size, this._scratch);
    this.voxelCount = res.count;
    this.hasInstSensorColor = Boolean(useInstSensorColor);
    this.hasMeta = true;
    this.hasIr16 = res.hasIr16;
    this._syncKey = syncKey;
    if (res.count <= 0) return 0;

    const gl = this.gl;
    gl.bindVertexArray(this.vao);
    uploadDynamicBuffer(gl, this.bufs.centers, res.centers);
    uploadDynamicBuffer(gl, this.bufs.rgb, res.rgb);
    if (this.hasInstSensorColor) {
      gl.enableVertexAttribArray(4);
      uploadDynamicBuffer(gl, this.bufs.sensorRgb, res.sensorRgb);
    } else {
      gl.disableVertexAttribArray(4);
    }
    gl.enableVertexAttribArray(5);
    uploadDynamicBuffer(gl, this.bufs.meta, res.meta);
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    return res.count;
  }

  drawBound() {
    if (this.voxelCount <= 0) return;
    const gl = this.gl;
    gl.bindVertexArray(this.vao);
    if (!this.hasInstSensorColor) gl.vertexAttrib3f(4, 1.0, 1.0, 1.0);
    if (!this.hasMeta) gl.vertexAttrib2f(5, 0.0, 0.0);
    gl.drawElementsInstanced(gl.TRIANGLES, 36, gl.UNSIGNED_SHORT, 0, this.voxelCount);
  }

  clear() {
    this.voxelCount = 0;
    this._syncKey = null;
  }

  dispose() {
    const gl = this.gl;
    this.clear();
    if (this.vao) { gl.deleteVertexArray(this.vao); this.vao = null; }
    if (this.cubeVbo) { gl.deleteBuffer(this.cubeVbo); this.cubeVbo = null; }
    if (this.cubeIbo) { gl.deleteBuffer(this.cubeIbo); this.cubeIbo = null; }
    for (const k of Object.keys(this.bufs)) {
      deleteDynamicBuffer(gl, this.bufs[k]);
    }
    this._scratch = null;
  }
}

/**
 * Draw one batched opaque voxel pass across `items`.
 * Each item: `{ renderer, worldOffset?, style?, sensorId?, slotIndex?, sensorOrigin? }`.
 */
export function drawVoxelPass(gl, items, ctx, opts = DEFAULT_RENDER_OPTIONS) {
  if (!items || items.length === 0) return;
  let any = false;
  for (let i = 0; i < items.length; i++) {
    if (items[i].renderer && items[i].renderer.voxelCount > 0) { any = true; break; }
  }
  if (!any) return;

  const P = getCachedProgram(gl, PROG_KEY, VOXEL_VS, VOXEL_FS);
  const u = P.u;
  const saved = captureDrawState(gl);

  try {
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LESS);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
    gl.enable(gl.CULL_FACE);
    gl.cullFace(gl.BACK);
    gl.frontFace(gl.CCW);

    gl.useProgram(P.prog);
    const colorModeIdx = COLOR_MODE_MAP[opts.colorMode] ?? 0;
    if (u.uCaptureMat != null) gl.uniformMatrix4fv(u.uCaptureMat, false, ctx.captureMat || IDENTITY_M4);
    if (u.uViewProj != null) gl.uniformMatrix4fv(u.uViewProj, false, ctx.viewProj);
    if (u.uCamPos != null) gl.uniform3f(u.uCamPos, ctx.camPos[0], ctx.camPos[1], ctx.camPos[2]);
    if (u.uColorMode != null) gl.uniform1i(u.uColorMode, colorModeIdx);
    if (u.uVoxelFill != null) gl.uniform1f(u.uVoxelFill, opts.voxelFill ?? 1.5);
    if (u.uFaceShade != null) gl.uniform1f(u.uFaceShade, opts.voxelFaceShade ?? 0.5);
    if (u.uTime != null) gl.uniform1f(u.uTime, ctx.time || 0.0);

    bindLightingUniforms(gl, u, ctx.lighting);
    bindDirectOutputUniforms(gl, u, ctx.directOutput, ctx.exposure ?? 1.0);

    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      const r = it.renderer;
      if (!r || r.voxelCount <= 0) continue;
      const off = it.worldOffset || [0, 0, 0];
      const orig = it.sensorOrigin || [0, 0, 0];
      const col = resolveSensorColorLin(it.style, it.sensorId ?? 0, it.slotIndex ?? 0);

      if (u.uVoxelSize != null) gl.uniform1f(u.uVoxelSize, r.voxelSize);
      if (u.uWorldOffset != null) gl.uniform3f(u.uWorldOffset, off[0], off[1], off[2]);
      if (u.uSensorOrigin != null) gl.uniform3f(u.uSensorOrigin, orig[0], orig[1], orig[2]);
      if (u.uSensorColor != null) gl.uniform3f(u.uSensorColor, col[0], col[1], col[2]);
      if (u.uUseInstSensorColor != null) {
        gl.uniform1f(u.uUseInstSensorColor, r.hasInstSensorColor ? 1.0 : 0.0);
      }
      if (u.uHasIr16 != null) gl.uniform1f(u.uHasIr16, r.hasIr16 ? 1.0 : 0.0);
      if (u.uDepthRangeM != null) {
        const [dMin, dMax] = getDepthRampRange(opts, r.isDemo);
        gl.uniform2f(u.uDepthRangeM, dMin, dMax);
      }

      r.drawBound();
    }
  } finally {
    restoreDrawState(gl, saved);
  }
}
