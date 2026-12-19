// Pure WebGL2 HDR depth-grid mesh renderer with async JPEG texturing and
// 2-pass receded-depth multi-camera MeshFusion (up to MAX_SHADER_SENSORS = 8).
// - GPU-unprojects kind:'depth' (CPV3 / K4AS) via uXyTable + UNPROJECT_UNIFORMS
//   and projects color-camera UVs via COLOR_UV_GLSL (uColorCrop = u0,v0,u1,v1).
// - Handles kind:'xyz' (CPV1 / CPV2) via a second VAO + uCaptureMat and aUv.
// - Decodes sRGB -> linear ONCE on both vertex rgb and RGBA8 JPEG textures.
// - Double-sided (CULL_FACE disabled) with dFdx/dFdy normals flipped toward viewer.

import {
  createDynamicBuffer,
  deleteDynamicBuffer,
  uploadDynamicBuffer,
} from '../gl_utils.js';
import { v3Norm } from '../math3d.js';
import {
  COLOR_MODE_GLSL,
  COLOR_MODE_MAP,
  COLOR_UV_GLSL,
  COMMON_MATH,
  DIRECT_OUT_GLSL,
  HEADER,
  LIGHTING_GLSL,
  WORLD_MORPH_GLSL,
  MAX_SHADER_SENSORS,
  UNPROJECT_UNIFORMS,
  bindDirectOutputUniforms,
  bindLightingUniforms,
  bindWorldMorphUniforms,
} from '../shader_common.js';
import {
  DEFAULT_RENDER_OPTIONS,
  IDENTITY_M4,
  SURFACE_COLOR_GLSL,
  bindColorUvUniforms,
  bindUnprojectUniforms,
  captureDrawState,
  computeGridToColor,
  ensureCellMap,
  getCachedProgram,
  getDepthClampMm,
  getDepthRampRange,
  getDummyTexture,
  nowMs,
  resolveFrameGrid,
  resolveSensorColorLin,
  restoreDrawState,
} from './frame_geom.js';

export const TEX_STALE_MS = 1500;
export const MESH_PASS_OPAQUE = 0;
export const MESH_PASS_FUSION_BLEND = 1;

export const MESH_VS = `${HEADER}
${COMMON_MATH}
${UNPROJECT_UNIFORMS}
${COLOR_UV_GLSL}

layout(location = 0) in vec3 aUOrPos;   // depth: (u, 0, 0) uint16; xyz: p_cap float32x3
layout(location = 1) in float aV;       // depth: v uint16
layout(location = 2) in float aDepthMm; // depth: smoothed depth in mm (float32)
layout(location = 3) in vec3 aRgb;      // sRGB uint8 normalized (disabled -> 1,1,1)
layout(location = 4) in vec2 aUv;       // xyz: crop-remapped UV (uint16 norm or float32)
layout(location = 5) in float aBorder;  // fusion border rings / 255 (uint8 norm; disabled -> 1)
layout(location = 6) in float aIr16;    // depth K4AS: uint16 (disabled -> 0)

uniform float uPreUnprojected;
uniform mat4 uCaptureMat;
uniform mat4 uView;
uniform mat4 uProj;
uniform int uPass;       // 0 = opaque base (receded when uFuseOn), 1 = fusion blend
uniform float uFuseOn;
uniform float uFuseEps;

out vec3 vWorldPos;
out vec3 vRgb;
out vec2 vUv;
out vec4 vMeta; // x=zMeters, y=border(0..1), z=ir16, w=valid

void main() {
  gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
  vWorldPos = vec3(0.0);
  vRgb = vec3(0.0);
  vUv = vec2(0.0);
  vMeta = vec4(0.0);

  vec3 pWorld;
  float zMeters;
  vec2 uv = vec2(0.0);

  if (uPreUnprojected > 0.5) {
    pWorld = (uCaptureMat * vec4(aUOrPos, 1.0)).xyz;
    if (uShellSep > 0.0001) {
      vec3 pullDir = safeNormalize(vec3(uSensorOrigin.x, 0.0, uSensorOrigin.z), vec3(0.0, 0.0, 1.0));
      pWorld += pullDir * uShellSep;
    }
    zMeters = length(pWorld - uSensorOrigin);
    uv = aUv;
  } else {
    vec3 pOpt;
    if (!unprojectGridOptical(aUOrPos.x, aV, aDepthMm, 0.0, pOpt, zMeters)) {
      return;
    }
    pWorld = uR_d2w * pOpt + uT_d2w;
    if (uShellSep > 0.0001) {
      vec3 pullDir = safeNormalize(vec3(uSensorOrigin.x, 0.0, uSensorOrigin.z), vec3(0.0, 0.0, 1.0));
      pWorld += pullDir * uShellSep;
    }
    if (uHasColorCalib > 0.5) {
      uv = projectColorUv(pOpt);
    }
  }

  vec4 mv = uView * vec4(pWorld, 1.0);
  if (uPass == 0 && uFuseOn > 0.5 && uFuseEps > 0.0) {
    float len = length(mv.xyz);
    if (len > 1e-5) {
      mv.xyz *= (len + uFuseEps) / len;
    }
  }
  gl_Position = uProj * mv;
  vWorldPos = pWorld;
  vRgb = srgbToLinear(aRgb);
  vUv = uv;
  vMeta = vec4(zMeters, aBorder, aIr16, 1.0);
}
`;

export const MESH_FS = `${HEADER}
${COMMON_MATH}
${COLOR_MODE_GLSL}
${LIGHTING_GLSL}
${WORLD_MORPH_GLSL}
${SURFACE_COLOR_GLSL}
${DIRECT_OUT_GLSL}

uniform sampler2D uColorTex;
uniform float uUseTex;
uniform vec2 uColorTexUvScale;
uniform vec2 uColorTexUvMax;
uniform vec3 uCamPos;
uniform vec3 uSensorColor;
uniform int uColorMode;
uniform int uPass;
uniform float uHasIr16;
uniform float uTime;
uniform vec2 uDepthRangeM;

// Multi-camera MeshFusion in scene world space (up to MAX_SHADER_SENSORS).
uniform float uFuseFeather;
uniform float uFuseAnglePow;
uniform float uFuseDebug;
uniform vec2 uFuseFovCos;
uniform int uFuseCount;
uniform int uFuseSelf;
uniform vec3 uFusePos[${MAX_SHADER_SENSORS}];
uniform vec3 uFuseFwd[${MAX_SHADER_SENSORS}];

in vec3 vWorldPos;
in vec3 vRgb;
in vec2 vUv;
in vec4 vMeta;

out vec4 fragColor;

float evalFusionAlpha(vec3 wp, vec3 nrm, float border) {
  if (uFuseSelf < 0 || uFuseCount < 2) return 1.0;
  float anglePow = max(uFuseAnglePow, 0.01);
  float wSelf = 0.0;
  float wTotal = 0.0;
  for (int i = 0; i < ${MAX_SHADER_SENSORS}; i++) {
    if (i >= uFuseCount) break;
    vec3 toCam = uFusePos[i] - wp;
    float dist = max(length(toCam), 1e-6);
    toCam /= dist;
    float w = pow(max(abs(dot(nrm, toCam)), 1e-6), anglePow);
    if (i == uFuseSelf) {
      w *= border;
      wSelf = w;
    } else {
      float inCone = smoothstep(uFuseFovCos.x, uFuseFovCos.y, dot(-toCam, uFuseFwd[i]));
      w *= inCone;
    }
    wTotal += w;
  }
  if (wTotal <= 1e-6) return border;
  return clamp(wSelf / wTotal, 0.0, 1.0);
}

void main() {
  // Compute screen-space derivatives in uniform control flow before any discard.
  vec3 dpx = dFdx(vWorldPos);
  vec3 dpy = dFdy(vWorldPos);
  vec2 sampleUv = clamp(vUv * uColorTexUvScale, vec2(0.0), uColorTexUvMax);
  vec3 texSrgb = (uUseTex > 0.5 && uColorMode == 2) ? texture(uColorTex, sampleUv).rgb : vec3(0.0);

  if (vMeta.w < 0.999) discard;

  vec3 V = safeNormalize(uCamPos - vWorldPos, vec3(0.0, 0.0, 1.0));
  vec3 nrm = safeNormalize(cross(dpx, dpy), V);
  if (dot(nrm, V) < 0.0) nrm = -nrm;

  vec3 linRgb = (uUseTex > 0.5 && uColorMode == 2) ? srgbToLinear(texSrgb) : vRgb;
  vec3 Lkey = safeNormalize(vec3(0.45, 0.78, 0.44), vec3(0.0, 1.0, 0.0));
  float ndotl = clamp(dot(nrm, Lkey), 0.0, 1.0);

  vec3 col = evalSurfaceColor(
    uColorMode,
    linRgb,
    uSensorColor,
    vWorldPos,
    nrm,
    V,
    vMeta.x,
    uDepthRangeM,
    vMeta.z,
    uHasIr16,
    uTime,
    ndotl
  );
  col = applyWorldMorph(col, vWorldPos, nrm, V);

  if (uPass == 1) {
    float border = clamp(vMeta.y * 255.0 / max(uFuseFeather, 1.0), 0.0, 1.0);
    float fuseA = evalFusionAlpha(vWorldPos, nrm, border);
    if (uFuseDebug > 0.5) {
      fragColor = vec4(encodeSceneColor(vec3(fuseA, 1.0 - fuseA, 0.0)), 1.0);
    } else {
      fragColor = vec4(encodeSceneColor(col), fuseA);
    }
  } else {
    fragColor = vec4(encodeSceneColor(col), 1.0);
  }
}
`;

// ---------------------------------------------------------------------------
// Pure CPU geometry helpers (headlessly testable, O(count) cellMap cleanup)
// ---------------------------------------------------------------------------

function resolveSmoothSchedule(iterations, lambda) {
  if (!(iterations > 0)) return { iters: 0, lam: 0 };
  if (iterations < 1) return { iters: 1, lam: Math.min(1, iterations) };
  return {
    iters: Math.min(8, Math.round(iterations)),
    lam: Math.max(0, Math.min(1, lambda)),
  };
}

function populateDepthCellMap(cell, indices, depthMm, count, gridW, gridH, flags, skipFlying, xyTable, stepU, stepV) {
  const total = gridW * gridH;
  const xy = xyTable ? xyTable.xy : null;
  const xyW = xyTable ? xyTable.width : 0;
  const xyH = xyTable ? xyTable.height : 0;
  const su = Math.max(1, stepU || 1);
  const sv = Math.max(1, stepV || 1);
  for (let k = 0; k < count; k++) {
    if (skipFlying && flags && (flags[k] & 1)) continue;
    if (!(depthMm[k] > 0.5)) continue;
    const gi = indices[k];
    if (gi < 0 || gi >= total) continue;
    if (xy) {
      const u = gi % gridW;
      const v = (gi - u) / gridW;
      let ix = (u * su + 0.5) | 0;
      let iy = (v * sv + 0.5) | 0;
      if (ix < 0) ix = 0; else if (ix >= xyW) ix = xyW - 1;
      if (iy < 0) iy = 0; else if (iy >= xyH) iy = xyH - 1;
      if (xy[(iy * xyW + ix) * 4 + 2] < 0.5) continue;
    }
    cell[gi] = k;
  }
}

function clearCellMap(cell, indices, count, total) {
  for (let k = 0; k < count; k++) {
    const gi = indices[k];
    if (gi >= 0 && gi < total) cell[gi] = -1;
  }
}

/**
 * Two-scan chamfer transform computing grid-ring distance to the nearest mesh
 * boundary (grid edge, missing 4-neighbor, or discontinuity where `isCut(k, j)`
 * is true). Expects `indices` in ascending row-major order and `cellMap`
 * populated with vertex indices (-1 for empty). Writes `min(rings, 255)` to `out`.
 */
export function buildBorderDistance({
  count,
  indices,
  cellMap,
  gridW,
  gridH,
  isCut = null,
  out = null,
}) {
  const dst = (out && out.length >= count) ? out : new Uint8Array(Math.max(count, 0));
  if (!(count > 0) || !(gridW > 0) || !(gridH > 0)) return dst.subarray(0, 0);
  const INF = 255;
  const total = gridW * gridH;

  for (let k = 0; k < count; k++) {
    const gi = indices[k];
    if (gi < 0 || gi >= total || cellMap[gi] !== k) {
      dst[k] = 0;
      continue;
    }
    const u = gi % gridW;
    const v = (gi - u) / gridW;
    let boundary = false;
    if (u === 0 || u + 1 >= gridW || v === 0 || v + 1 >= gridH) {
      boundary = true;
    } else {
      const l = cellMap[gi - 1];
      const r = cellMap[gi + 1];
      const t = cellMap[gi - gridW];
      const b = cellMap[gi + gridW];
      if (l < 0 || r < 0 || t < 0 || b < 0) {
        boundary = true;
      } else if (isCut && (isCut(k, l) || isCut(k, r) || isCut(k, t) || isCut(k, b))) {
        boundary = true;
      }
    }
    dst[k] = boundary ? 0 : INF;
  }

  // Forward scan (left, up).
  for (let k = 0; k < count; k++) {
    let d = dst[k];
    if (d === 0) continue;
    const gi = indices[k];
    const u = gi % gridW;
    if (u > 0) {
      const l = cellMap[gi - 1];
      if (l >= 0 && dst[l] + 1 < d) d = dst[l] + 1;
    }
    if (gi >= gridW) {
      const t = cellMap[gi - gridW];
      if (t >= 0 && dst[t] + 1 < d) d = dst[t] + 1;
    }
    dst[k] = d;
  }

  // Backward scan (right, down).
  for (let k = count - 1; k >= 0; k--) {
    let d = dst[k];
    if (d === 0) continue;
    const gi = indices[k];
    const u = gi % gridW;
    if (u + 1 < gridW) {
      const r = cellMap[gi + 1];
      if (r >= 0 && dst[r] + 1 < d) d = dst[r] + 1;
    }
    if (gi + gridW < total) {
      const b = cellMap[gi + gridW];
      if (b >= 0 && dst[b] + 1 < d) d = dst[b] + 1;
    }
    dst[k] = d;
  }

  return dst.subarray(0, count);
}

/**
 * Edge-preserving Laplacian smoothing on packed depth values (mm).
 * Skips 4-neighbors whose depth differs by more than `maxEdgeMm`.
 * Returns a Float32Array subarray of length `count`.
 */
export function smoothDepthGrid({
  depthMm,
  count,
  indices,
  gridW,
  gridH,
  maxEdgeMm = undefined,
  maxEdge = 0.08,
  iterations = 1,
  lambda = 0.5,
  flags = null,
  skipFlying = false,
  noiseDeltaMm = null,
  noiseScale = 0,
  depthRangeMm = null,
  cellMap = null,
  cellMapPopulated = false,
  out = null,
  scratch = null,
}) {
  if (!(count > 0)) return new Float32Array(0);
  const maxD = maxEdgeMm !== undefined ? maxEdgeMm : maxEdge * 1000;
  let a = (out && out.length >= count)
    ? out
    : (scratch && scratch.depthA && scratch.depthA.length >= count ? scratch.depthA : new Float32Array(count));
  if (!out && scratch) scratch.depthA = a;

  const hasNoise = Boolean(noiseDeltaMm && noiseScale !== 0 && noiseDeltaMm.length >= count);
  const minMm = depthRangeMm ? depthRangeMm[0] : 1;
  const maxMm = depthRangeMm ? depthRangeMm[1] : 65535;
  for (let k = 0; k < count; k++) {
    let z = depthMm[k];
    if (z > 0.5 && hasNoise) {
      z += noiseDeltaMm[k] * noiseScale;
      if (z < minMm) z = minMm;
      else if (z > maxMm) z = maxMm;
    }
    a[k] = z;
  }

  const { iters, lam } = resolveSmoothSchedule(iterations, lambda);
  if (iters <= 0 || lam <= 0 || !(gridW > 0) || !(gridH > 0) || !indices) {
    return a.subarray(0, count);
  }

  const total = gridW * gridH;
  const ownsCell = !cellMapPopulated;
  const cell = (cellMap && cellMap.length >= total) ? cellMap : ensureCellMap(scratch, total);
  if (ownsCell) {
    populateDepthCellMap(cell, indices, a, count, gridW, gridH, flags, skipFlying, null, 1, 1);
  }

  let b = (scratch && scratch.depthB && scratch.depthB.length >= count)
    ? scratch.depthB
    : new Float32Array(count);
  if (scratch) scratch.depthB = b;

  let src = a;
  let dst = b;
  for (let it = 0; it < iters; it++) {
    for (let k = 0; k < count; k++) {
      const z = src[k];
      const gi = indices[k];
      if (!(z > 0.5) || gi < 0 || gi >= total || cell[gi] !== k) {
        dst[k] = z;
        continue;
      }
      const u = gi % gridW;
      let sum = 0;
      let n = 0;
      if (u > 0) {
        const j = cell[gi - 1];
        if (j >= 0) {
          const zj = src[j];
          const dz = zj - z;
          if (dz >= -maxD && dz <= maxD) { sum += zj; n++; }
        }
      }
      if (u + 1 < gridW) {
        const j = cell[gi + 1];
        if (j >= 0) {
          const zj = src[j];
          const dz = zj - z;
          if (dz >= -maxD && dz <= maxD) { sum += zj; n++; }
        }
      }
      if (gi >= gridW) {
        const j = cell[gi - gridW];
        if (j >= 0) {
          const zj = src[j];
          const dz = zj - z;
          if (dz >= -maxD && dz <= maxD) { sum += zj; n++; }
        }
      }
      if (gi + gridW < total) {
        const j = cell[gi + gridW];
        if (j >= 0) {
          const zj = src[j];
          const dz = zj - z;
          if (dz >= -maxD && dz <= maxD) { sum += zj; n++; }
        }
      }
      dst[k] = n > 0 ? z + lam * (sum / n - z) : z;
    }
    const tmp = src;
    src = dst;
    dst = tmp;
  }

  if (ownsCell) clearCellMap(cell, indices, count, total);
  if (out && src !== out) {
    out.set(src.subarray(0, count));
    return out.subarray(0, count);
  }
  return src.subarray(0, count);
}

/**
 * Edge-preserving Laplacian smoothing on 3D positions (metres) for kind:'xyz'.
 * Never mutates the input `positions` array unless `out === positions`.
 */
export function smoothPositionsGrid({
  positions,
  count,
  indices,
  gridW,
  gridH,
  maxEdge = 0.08,
  iterations = 1,
  lambda = 0.5,
  cellMap = null,
  cellMapPopulated = false,
  scratch = null,
}) {
  if (!(count > 0)) return new Float32Array(0);
  const floats = count * 3;
  const { iters, lam } = resolveSmoothSchedule(iterations, lambda);
  if (iters <= 0 || lam <= 0 || !(gridW > 0) || !(gridH > 0) || !indices) {
    return positions.subarray(0, floats);
  }

  let a = (scratch && scratch.posA && scratch.posA.length >= floats)
    ? scratch.posA
    : new Float32Array(floats);
  let b = (scratch && scratch.posB && scratch.posB.length >= floats)
    ? scratch.posB
    : new Float32Array(floats);
  if (scratch) {
    scratch.posA = a;
    scratch.posB = b;
  }
  a.set(positions.subarray(0, floats));

  const total = gridW * gridH;
  const ownsCell = !cellMapPopulated;
  const cell = (cellMap && cellMap.length >= total) ? cellMap : ensureCellMap(scratch, total);
  if (ownsCell) {
    for (let k = 0; k < count; k++) {
      const gi = indices[k];
      if (gi >= 0 && gi < total) cell[gi] = k;
    }
  }

  const maxEdge2 = maxEdge * maxEdge;
  let src = a;
  let dst = b;
  for (let it = 0; it < iters; it++) {
    for (let k = 0; k < count; k++) {
      const k3 = k * 3;
      const x = src[k3], y = src[k3 + 1], z = src[k3 + 2];
      const gi = indices[k];
      if (gi < 0 || gi >= total || cell[gi] !== k) {
        dst[k3] = x; dst[k3 + 1] = y; dst[k3 + 2] = z;
        continue;
      }
      const u = gi % gridW;
      let sx = 0, sy = 0, sz = 0, n = 0;
      if (u > 0) {
        const j = cell[gi - 1];
        if (j >= 0) {
          const j3 = j * 3;
          const dx = src[j3] - x, dy = src[j3 + 1] - y, dz = src[j3 + 2] - z;
          if (dx * dx + dy * dy + dz * dz <= maxEdge2) {
            sx += src[j3]; sy += src[j3 + 1]; sz += src[j3 + 2]; n++;
          }
        }
      }
      if (u + 1 < gridW) {
        const j = cell[gi + 1];
        if (j >= 0) {
          const j3 = j * 3;
          const dx = src[j3] - x, dy = src[j3 + 1] - y, dz = src[j3 + 2] - z;
          if (dx * dx + dy * dy + dz * dz <= maxEdge2) {
            sx += src[j3]; sy += src[j3 + 1]; sz += src[j3 + 2]; n++;
          }
        }
      }
      if (gi >= gridW) {
        const j = cell[gi - gridW];
        if (j >= 0) {
          const j3 = j * 3;
          const dx = src[j3] - x, dy = src[j3 + 1] - y, dz = src[j3 + 2] - z;
          if (dx * dx + dy * dy + dz * dz <= maxEdge2) {
            sx += src[j3]; sy += src[j3 + 1]; sz += src[j3 + 2]; n++;
          }
        }
      }
      if (gi + gridW < total) {
        const j = cell[gi + gridW];
        if (j >= 0) {
          const j3 = j * 3;
          const dx = src[j3] - x, dy = src[j3 + 1] - y, dz = src[j3 + 2] - z;
          if (dx * dx + dy * dy + dz * dz <= maxEdge2) {
            sx += src[j3]; sy += src[j3 + 1]; sz += src[j3 + 2]; n++;
          }
        }
      }
      if (n > 0) {
        const inv = 1 / n;
        dst[k3] = x + lam * (sx * inv - x);
        dst[k3 + 1] = y + lam * (sy * inv - y);
        dst[k3 + 2] = z + lam * (sz * inv - z);
      } else {
        dst[k3] = x; dst[k3 + 1] = y; dst[k3 + 2] = z;
      }
    }
    const tmp = src;
    src = dst;
    dst = tmp;
  }

  if (ownsCell) clearCellMap(cell, indices, count, total);
  return src.subarray(0, floats);
}

/**
 * Triangulate a sparse depth grid in O(count) using raw depth deltas (mm).
 * Clears only touched entries of `cellMap` (unless `cellMapPopulated` is true).
 * Returns `{ indices: Uint32Array, indexCount, triCount }`.
 */
export function triangulateDepthGrid({
  depthMm,
  count,
  indices,
  gridW,
  gridH,
  maxEdgeMm = undefined,
  maxEdge = 0.08,
  flags = null,
  skipFlying = false,
  xyTable = null,
  stepU = 1,
  stepV = 1,
  cellMap = null,
  cellMapPopulated = false,
  outIndices = null,
  scratch = null,
}) {
  if (!(count >= 3) || !(gridW >= 2) || !(gridH >= 2) || !indices || !depthMm) {
    return { indices: new Uint32Array(0), indexCount: 0, triCount: 0 };
  }
  const maxD = maxEdgeMm !== undefined ? maxEdgeMm : maxEdge * 1000;
  const total = gridW * gridH;
  const ownsCell = !cellMapPopulated;
  const cell = (cellMap && cellMap.length >= total) ? cellMap : ensureCellMap(scratch, total);
  if (ownsCell) {
    populateDepthCellMap(cell, indices, depthMm, count, gridW, gridH, flags, skipFlying, xyTable, stepU, stepV);
  }

  // Planar grid triangulation on V vertices has at most 2V - 5 triangles (<= 6V indices).
  const need = count * 6;
  let out = (outIndices && outIndices.length >= need)
    ? outIndices
    : (scratch && scratch.triIndices && scratch.triIndices.length >= need
      ? scratch.triIndices
      : new Uint32Array(need));
  if (!outIndices && scratch) scratch.triIndices = out;

  let n = 0;
  for (let k = 0; k < count; k++) {
    const gi = indices[k];
    if (gi < 0 || gi >= total || cell[gi] !== k) continue;
    const u = gi % gridW;
    const v = (gi - u) / gridW;
    if (v + 1 >= gridH) continue;
    const zk = depthMm[k];

    if (u + 1 < gridW) {
      const b = cell[gi + 1];
      const c = cell[gi + gridW];
      const d = cell[gi + gridW + 1];
      if (b >= 0 && c >= 0 && d >= 0) {
        const zb = depthMm[b], zc = depthMm[c], zd = depthMm[d];
        const dBC = Math.abs(zb - zc);
        const dKD = Math.abs(zk - zd);
        if (dBC <= dKD) {
          if (Math.abs(zk - zc) <= maxD && dBC <= maxD && Math.abs(zb - zk) <= maxD) {
            out[n] = k; out[n + 1] = c; out[n + 2] = b; n += 3;
          }
          if (dBC <= maxD && Math.abs(zc - zd) <= maxD && Math.abs(zd - zb) <= maxD) {
            out[n] = b; out[n + 1] = c; out[n + 2] = d; n += 3;
          }
        } else {
          if (Math.abs(zk - zc) <= maxD && Math.abs(zc - zd) <= maxD && dKD <= maxD) {
            out[n] = k; out[n + 1] = c; out[n + 2] = d; n += 3;
          }
          if (dKD <= maxD && Math.abs(zd - zb) <= maxD && Math.abs(zb - zk) <= maxD) {
            out[n] = k; out[n + 1] = d; out[n + 2] = b; n += 3;
          }
        }
      } else if (c >= 0 && b >= 0) {
        const zb = depthMm[b], zc = depthMm[c];
        if (Math.abs(zk - zc) <= maxD && Math.abs(zc - zb) <= maxD && Math.abs(zb - zk) <= maxD) {
          out[n] = k; out[n + 1] = c; out[n + 2] = b; n += 3;
        }
      } else if (c >= 0 && d >= 0) {
        const zc = depthMm[c], zd = depthMm[d];
        if (Math.abs(zk - zc) <= maxD && Math.abs(zc - zd) <= maxD && Math.abs(zd - zk) <= maxD) {
          out[n] = k; out[n + 1] = c; out[n + 2] = d; n += 3;
        }
      } else if (b >= 0 && d >= 0) {
        const zb = depthMm[b], zd = depthMm[d];
        if (Math.abs(zk - zd) <= maxD && Math.abs(zd - zb) <= maxD && Math.abs(zb - zk) <= maxD) {
          out[n] = k; out[n + 1] = d; out[n + 2] = b; n += 3;
        }
      }
    }

    // Quad to our left whose top-left corner is missing.
    if (u > 0 && cell[gi - 1] < 0) {
      const cL = cell[gi - 1 + gridW];
      const dL = cell[gi + gridW];
      if (cL >= 0 && dL >= 0) {
        const zc = depthMm[cL], zd = depthMm[dL];
        if (Math.abs(zk - zc) <= maxD && Math.abs(zc - zd) <= maxD && Math.abs(zd - zk) <= maxD) {
          out[n] = k; out[n + 1] = cL; out[n + 2] = dL; n += 3;
        }
      }
    }
  }

  if (ownsCell) clearCellMap(cell, indices, count, total);
  return { indices: out.subarray(0, n), indexCount: n, triCount: (n / 3) | 0 };
}

function distSq3(pos, i, j) {
  const i3 = i * 3, j3 = j * 3;
  const dx = pos[i3] - pos[j3];
  const dy = pos[i3 + 1] - pos[j3 + 1];
  const dz = pos[i3 + 2] - pos[j3 + 2];
  return dx * dx + dy * dy + dz * dz;
}

/** Triangulate a sparse 3D-position grid in O(count) using 3D edge length `maxEdge` (m). */
export function triangulateXyzGrid({
  positions,
  count,
  indices,
  gridW,
  gridH,
  maxEdge = 0.08,
  cellMap = null,
  cellMapPopulated = false,
  outIndices = null,
  scratch = null,
}) {
  if (!(count >= 3) || !(gridW >= 2) || !(gridH >= 2) || !indices || !positions) {
    return { indices: new Uint32Array(0), indexCount: 0, triCount: 0 };
  }
  const maxE2 = maxEdge * maxEdge;
  const total = gridW * gridH;
  const ownsCell = !cellMapPopulated;
  const cell = (cellMap && cellMap.length >= total) ? cellMap : ensureCellMap(scratch, total);
  if (ownsCell) {
    for (let k = 0; k < count; k++) {
      const gi = indices[k];
      if (gi >= 0 && gi < total) cell[gi] = k;
    }
  }

  const need = count * 6;
  let out = (outIndices && outIndices.length >= need)
    ? outIndices
    : (scratch && scratch.triIndices && scratch.triIndices.length >= need
      ? scratch.triIndices
      : new Uint32Array(need));
  if (!outIndices && scratch) scratch.triIndices = out;

  let n = 0;
  for (let k = 0; k < count; k++) {
    const gi = indices[k];
    if (gi < 0 || gi >= total || cell[gi] !== k) continue;
    const u = gi % gridW;
    const v = (gi - u) / gridW;
    if (v + 1 >= gridH) continue;

    if (u + 1 < gridW) {
      const b = cell[gi + 1];
      const c = cell[gi + gridW];
      const d = cell[gi + gridW + 1];
      if (b >= 0 && c >= 0 && d >= 0) {
        const dBC = distSq3(positions, b, c);
        const dKD = distSq3(positions, k, d);
        if (dBC <= dKD) {
          if (dBC <= maxE2 && distSq3(positions, k, c) <= maxE2 && distSq3(positions, b, k) <= maxE2) {
            out[n] = k; out[n + 1] = c; out[n + 2] = b; n += 3;
          }
          if (dBC <= maxE2 && distSq3(positions, c, d) <= maxE2 && distSq3(positions, d, b) <= maxE2) {
            out[n] = b; out[n + 1] = c; out[n + 2] = d; n += 3;
          }
        } else {
          if (dKD <= maxE2 && distSq3(positions, k, c) <= maxE2 && distSq3(positions, c, d) <= maxE2) {
            out[n] = k; out[n + 1] = c; out[n + 2] = d; n += 3;
          }
          if (dKD <= maxE2 && distSq3(positions, d, b) <= maxE2 && distSq3(positions, b, k) <= maxE2) {
            out[n] = k; out[n + 1] = d; out[n + 2] = b; n += 3;
          }
        }
      } else if (c >= 0 && b >= 0) {
        if (distSq3(positions, k, c) <= maxE2 && distSq3(positions, c, b) <= maxE2 && distSq3(positions, b, k) <= maxE2) {
          out[n] = k; out[n + 1] = c; out[n + 2] = b; n += 3;
        }
      } else if (c >= 0 && d >= 0) {
        if (distSq3(positions, k, c) <= maxE2 && distSq3(positions, c, d) <= maxE2 && distSq3(positions, d, k) <= maxE2) {
          out[n] = k; out[n + 1] = c; out[n + 2] = d; n += 3;
        }
      } else if (b >= 0 && d >= 0) {
        if (distSq3(positions, k, d) <= maxE2 && distSq3(positions, d, b) <= maxE2 && distSq3(positions, b, k) <= maxE2) {
          out[n] = k; out[n + 1] = d; out[n + 2] = b; n += 3;
        }
      }
    }

    if (u > 0 && cell[gi - 1] < 0) {
      const cL = cell[gi - 1 + gridW];
      const dL = cell[gi + gridW];
      if (cL >= 0 && dL >= 0) {
        if (distSq3(positions, k, cL) <= maxE2 && distSq3(positions, cL, dL) <= maxE2 && distSq3(positions, dL, k) <= maxE2) {
          out[n] = k; out[n + 1] = cL; out[n + 2] = dL; n += 3;
        }
      }
    }
  }

  if (ownsCell) clearCellMap(cell, indices, count, total);
  return { indices: out.subarray(0, n), indexCount: n, triCount: (n / 3) | 0 };
}

// ---------------------------------------------------------------------------
// Per-sensor MeshCloudRenderer
// ---------------------------------------------------------------------------

const PROG_KEY = 'crypt_mesh_v1';

export class MeshCloudRenderer {
  constructor(gl, { enableFusion = true, decodeJpeg = null } = {}) {
    this.gl = gl;
    this.enableFusion = Boolean(enableFusion);
    this._decodeJpeg = typeof decodeJpeg === 'function' ? decodeJpeg : null;
    this.count = 0;
    this.indexCount = 0;
    this.triCount = 0;
    this.kind = 'depth';
    this.isDemo = false;
    this.stepU = 1;
    this.stepV = 1;
    this.hasRgb = false;
    this.hasUv = false;
    this.hasBorder = false;
    this.hasIr16 = false;
    this._uvIsFloat = false;
    this._syncKey = null;
    this._disposed = false;

    // Async JPEG texture state (fixed-size RGBA8 sub-rect + atomic frame+bitmap commit).
    this._tex = null;
    this._hasTex = false;
    this._texAllocW = 0;
    this._texAllocH = 0;
    this._texContentW = 0;
    this._texContentH = 0;
    this._texCrop = [0, 0, 1, 1];
    this._texEpoch = 0;
    this._texDecoding = false;
    this._texPending = null;
    this._readyAtomic = null;
    this._inFlightTexKey = null;
    // 3-slot reusable frame-array pool (pending / decoding / ready) so atomic
    // textured frames are immune to CpvScratchPool ring wraparound under slow
    // JPEG decode while keeping 0 steady-state GC allocations.
    this._atomicSlots = [{}, {}, {}];
    this._decodingSlot = -1;
    this._readySlot = -1;
    this._texLastDecodeMs = 0;
    this._texLastArrivalMs = 0;
    this._lastGeomFrameMs = 0;
    this._lastTexFrameKey = null;

    this._scratch = {
      cellMap: null,
      indices: null,
      depthA: null,
      depthB: null,
      posA: null,
      posB: null,
      triIndices: null,
      border: null,
    };

    this.bufs = {
      u: createDynamicBuffer(gl),
      v: createDynamicBuffer(gl),
      depthMm: createDynamicBuffer(gl),
      pos: createDynamicBuffer(gl),
      rgb: createDynamicBuffer(gl),
      uv: createDynamicBuffer(gl),
      border: createDynamicBuffer(gl),
      ir16: createDynamicBuffer(gl),
      ibo: createDynamicBuffer(gl, gl.ELEMENT_ARRAY_BUFFER),
    };

    this.vaoDepth = gl.createVertexArray();
    gl.bindVertexArray(this.vaoDepth);
    this._ptr(0, this.bufs.u, 1, gl.UNSIGNED_SHORT, false, true);
    this._ptr(1, this.bufs.v, 1, gl.UNSIGNED_SHORT, false, true);
    this._ptr(2, this.bufs.depthMm, 1, gl.FLOAT, false, true);
    this._ptr(3, this.bufs.rgb, 3, gl.UNSIGNED_BYTE, true, false);
    gl.disableVertexAttribArray(4);
    this._ptr(5, this.bufs.border, 1, gl.UNSIGNED_BYTE, true, false);
    this._ptr(6, this.bufs.ir16, 1, gl.UNSIGNED_SHORT, false, false);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.bufs.ibo.buf);

    this.vaoXyz = gl.createVertexArray();
    gl.bindVertexArray(this.vaoXyz);
    this._ptr(0, this.bufs.pos, 3, gl.FLOAT, false, true);
    gl.disableVertexAttribArray(1);
    gl.disableVertexAttribArray(2);
    this._ptr(3, this.bufs.rgb, 3, gl.UNSIGNED_BYTE, true, false);
    this._ptr(4, this.bufs.uv, 2, gl.UNSIGNED_SHORT, true, false);
    this._ptr(5, this.bufs.border, 1, gl.UNSIGNED_BYTE, true, false);
    gl.disableVertexAttribArray(6);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.bufs.ibo.buf);

    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }

  _ptr(loc, entry, size, type, norm, enabled) {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, entry.buf);
    gl.vertexAttribPointer(loc, size, type, norm, 0, 0);
    if (enabled) gl.enableVertexAttribArray(loc);
    else gl.disableVertexAttribArray(loc);
  }

  _setAttrEnabled(loc, enabled) {
    if (enabled) this.gl.enableVertexAttribArray(loc);
    else this.gl.disableVertexAttribArray(loc);
  }

  setJpegDecoder(fn) {
    this._decodeJpeg = typeof fn === 'function' ? fn : null;
  }

  _canAsyncDecode() {
    return Boolean(
      this._decodeJpeg ||
      (typeof createImageBitmap === 'function' && typeof Blob === 'function')
    );
  }

  _uploadBitmapSubImage(bmp, crop) {
    const gl = this.gl;
    const bw = (bmp && bmp.width) | 0;
    const bh = (bmp && bmp.height) | 0;
    if (bw <= 0 || bh <= 0) return;

    if (!this._tex) {
      this._tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, this._tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    } else {
      gl.bindTexture(gl.TEXTURE_2D, this._tex);
    }
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);

    // Allocate fixed-size (64px-rounded) RGBA8 storage once, then update via
    // texSubImage2D on subsequent frames so varying crop rects never reallocate.
    if (bw > this._texAllocW || bh > this._texAllocH) {
      const nextW = Math.max(this._texAllocW, (bw + 63) & ~63);
      const nextH = Math.max(this._texAllocH, (bh + 63) & ~63);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, nextW, nextH, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      this._texAllocW = nextW;
      this._texAllocH = nextH;
    }
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, bmp);
    gl.bindTexture(gl.TEXTURE_2D, null);

    this._texContentW = bw;
    this._texContentH = bh;
    this._texCrop = crop;
    this._texLastDecodeMs = nowMs();
    this._hasTex = true;
  }

  /**
   * Commit any decoded `{ frame, bitmap, crop }` pair atomically on the rAF
   * tick so geometry, texture pixels, and crop rect always match frame-for-frame.
   * Returns `true` if a new atomic frame was committed.
   */
  commitReadyAtomic() {
    if (this._disposed || !this._readyAtomic) return false;
    const ready = this._readyAtomic;
    this._readyAtomic = null;
    try {
      if (ready.epoch !== this._texEpoch) {
        if (ready.bitmap && typeof ready.bitmap.close === 'function') ready.bitmap.close();
        return false;
      }
      try {
        this._uploadBitmapSubImage(ready.bitmap, ready.crop);
      } finally {
        if (ready.bitmap && typeof ready.bitmap.close === 'function') ready.bitmap.close();
      }
      if (ready.frame) {
        this._uploadGeometryImmediate(ready.frame, ready.calib, ready.opts);
      }
      return true;
    } finally {
      if (this._readySlot === ready.slotIdx) this._readySlot = -1;
    }
  }

  /**
   * Upload/rebuild mesh geometry for `frame`. Returns `triCount`.
   * `opts`: `{ maxEdge, smoothing, skipFlying, noiseScale, needBorder, allowTexture, syncKey, frameToken }`.
   */
  uploadFrame(frame, calib = null, opts = {}) {
    const {
      allowTexture = true,
      syncKey = null,
      frameToken = null,
    } = opts;

    // First commit any completed off-thread atomic {frame, bitmap, crop} packet.
    this.commitReadyAtomic();

    if (syncKey !== null && this._syncKey === syncKey) {
      return this.triCount;
    }

    if (!frame || !(frame.count > 0)) {
      this.count = 0;
      this.indexCount = 0;
      this.triCount = 0;
      this._syncKey = syncKey;
      return 0;
    }

    // Handle optional JPEG texture atomically: decode off-thread first, then
    // upload { geometry, bitmap, crop } together on the same rAF tick so moving
    // subjects never suffer 1-3 frame texture/crop desync.
    const now = nowMs();
    const texKey = frameToken !== null ? frameToken : (frame.frameKey ?? frame);
    const hasTexBytes = Boolean(allowTexture && frame.texture && frame.texture.data && frame.texture.data.length > 0);
    if (hasTexBytes && this._canAsyncDecode()) {
      if (texKey !== this._lastTexFrameKey) {
        this._lastTexFrameKey = texKey;
        this._texLastArrivalMs = now;
        this._lastGeomFrameMs = now;
        this._inFlightTexKey = texKey;
        this._enqueueAtomicTexture(frame, calib, opts, texKey);
      }
      // Hold the previous synced mesh ONLY while this frame's atomic decode is
      // still in flight (so pausing + tweaking mesh sliders or decode failure
      // still rebuilds geometry cleanly).
      if (this._inFlightTexKey === texKey && this.triCount > 0) {
        return this.triCount;
      }
      // First frame with no prior geometry, or parameter change after decode:
      // upload geometry immediately.
      return this._uploadGeometryImmediate(frame, calib, opts);
    }

    if (texKey !== this._lastTexFrameKey) {
      this._lastTexFrameKey = texKey;
      this._lastGeomFrameMs = now;
      this.checkTextureStale(now);
    }

    return this._uploadGeometryImmediate(frame, calib, opts);
  }

  _uploadGeometryImmediate(frame, calib = null, opts = {}) {
    const {
      maxEdge = 0.08,
      smoothing = 1,
      skipFlying = false,
      noiseScale = 1.0,
      needBorder = false,
      syncKey = null,
    } = opts;

    const gl = this.gl;
    if (!frame || !(frame.count > 0)) {
      this.count = 0;
      this.indexCount = 0;
      this.triCount = 0;
      this._syncKey = syncKey;
      return 0;
    }

    const grid = resolveFrameGrid(frame, this._scratch);
    if (!grid || grid.width < 2 || grid.height < 2) {
      this.count = 0;
      this.indexCount = 0;
      this.triCount = 0;
      this._syncKey = syncKey;
      return 0;
    }

    const n = frame.count | 0;
    const gridW = grid.width;
    const gridH = grid.height;
    const gIdx = grid.indices;
    const total = gridW * gridH;
    const cell = ensureCellMap(this._scratch, total);
    const wantBorder = this.enableFusion && Boolean(needBorder);
    this.isDemo = Boolean(frame.isDemo);

    let triRes;
    let borderView = null;

    if (frame.kind === 'xyz') {
      if (!frame.positions || frame.positions.length < n * 3) {
        this.count = 0;
        this.indexCount = 0;
        this.triCount = 0;
        this._syncKey = syncKey;
        return 0;
      }
      this.kind = 'xyz';
      this.stepU = 1;
      this.stepV = 1;
      this.hasRgb = Boolean(frame.rgb && frame.rgb.length >= n * 3);
      this.hasUv = Boolean(frame.uv && frame.uv.length >= n * 2);
      this.hasIr16 = false;
      this.hasBorder = wantBorder;

      for (let k = 0; k < n; k++) {
        const gi = gIdx[k];
        if (gi >= 0 && gi < total) cell[gi] = k;
      }

      const smoothedPos = smoothPositionsGrid({
        positions: frame.positions,
        count: n,
        indices: gIdx,
        gridW,
        gridH,
        maxEdge,
        iterations: smoothing,
        cellMap: cell,
        cellMapPopulated: true,
        scratch: this._scratch,
      });

      triRes = triangulateXyzGrid({
        positions: smoothedPos,
        count: n,
        indices: gIdx,
        gridW,
        gridH,
        maxEdge,
        cellMap: cell,
        cellMapPopulated: true,
        scratch: this._scratch,
      });

      if (wantBorder) {
        if (!this._scratch.border || this._scratch.border.length < n) {
          this._scratch.border = new Uint8Array(n);
        }
        const maxE2 = maxEdge * maxEdge;
        borderView = buildBorderDistance({
          count: n,
          indices: gIdx,
          cellMap: cell,
          gridW,
          gridH,
          isCut: (i, j) => distSq3(smoothedPos, i, j) > maxE2,
          out: this._scratch.border,
        });
      }

      clearCellMap(cell, gIdx, n, total);

      gl.bindVertexArray(this.vaoXyz);
      uploadDynamicBuffer(gl, this.bufs.pos, smoothedPos);
      this._setAttrEnabled(3, this.hasRgb);
      if (this.hasRgb) {
        uploadDynamicBuffer(gl, this.bufs.rgb, frame.rgb.subarray(0, n * 3));
      }
      this._setAttrEnabled(4, this.hasUv);
      if (this.hasUv) {
        const isFloat = frame.uv instanceof Float32Array;
        uploadDynamicBuffer(gl, this.bufs.uv, frame.uv.subarray(0, n * 2));
        if (isFloat !== this._uvIsFloat) {
          this._uvIsFloat = isFloat;
          gl.bindBuffer(gl.ARRAY_BUFFER, this.bufs.uv.buf);
          gl.vertexAttribPointer(4, 2, isFloat ? gl.FLOAT : gl.UNSIGNED_SHORT, !isFloat, 0, 0);
        }
      }
      this._setAttrEnabled(5, this.hasBorder);
      if (this.hasBorder && borderView) {
        uploadDynamicBuffer(gl, this.bufs.border, borderView);
      }
      if (triRes.indexCount > 0) {
        uploadDynamicBuffer(gl, this.bufs.ibo, triRes.indices);
      }
      gl.bindVertexArray(null);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
    } else {
      // kind === 'depth'
      if (!frame.u || !frame.v || !frame.depthMm ||
          frame.u.length < n || frame.v.length < n || frame.depthMm.length < n) {
        this.count = 0;
        this.indexCount = 0;
        this.triCount = 0;
        this._syncKey = syncKey;
        return 0;
      }
      this.kind = 'depth';
      this.stepU = Math.max(1, frame.stepU || 1);
      this.stepV = Math.max(1, frame.stepV || 1);
      this.hasRgb = Boolean(frame.rgb && frame.rgb.length >= n * 3);
      this.hasUv = false;
      this.hasIr16 = Boolean(frame.ir16 && frame.ir16.length >= n);
      this.hasBorder = wantBorder;

      const maxEdgeMm = maxEdge * 1000;
      const xyTable = calib && calib.xyTable ? calib.xyTable : null;
      populateDepthCellMap(
        cell, gIdx, frame.depthMm, n, gridW, gridH,
        frame.flags, skipFlying, xyTable, this.stepU, this.stepV
      );

      const smoothedDepth = smoothDepthGrid({
        depthMm: frame.depthMm,
        count: n,
        indices: gIdx,
        gridW,
        gridH,
        maxEdgeMm,
        iterations: smoothing,
        flags: frame.flags,
        skipFlying,
        noiseDeltaMm: frame.noiseDeltaMm,
        noiseScale,
        depthRangeMm: getDepthClampMm(this.isDemo),
        cellMap: cell,
        cellMapPopulated: true,
        scratch: this._scratch,
      });

      triRes = triangulateDepthGrid({
        depthMm: smoothedDepth,
        count: n,
        indices: gIdx,
        gridW,
        gridH,
        maxEdgeMm,
        cellMap: cell,
        cellMapPopulated: true,
        scratch: this._scratch,
      });

      if (wantBorder) {
        if (!this._scratch.border || this._scratch.border.length < n) {
          this._scratch.border = new Uint8Array(n);
        }
        borderView = buildBorderDistance({
          count: n,
          indices: gIdx,
          cellMap: cell,
          gridW,
          gridH,
          isCut: (i, j) => {
            const dz = smoothedDepth[i] - smoothedDepth[j];
            return dz < -maxEdgeMm || dz > maxEdgeMm;
          },
          out: this._scratch.border,
        });
      }

      clearCellMap(cell, gIdx, n, total);

      gl.bindVertexArray(this.vaoDepth);
      uploadDynamicBuffer(gl, this.bufs.u, frame.u.subarray(0, n));
      uploadDynamicBuffer(gl, this.bufs.v, frame.v.subarray(0, n));
      uploadDynamicBuffer(gl, this.bufs.depthMm, smoothedDepth);
      this._setAttrEnabled(3, this.hasRgb);
      if (this.hasRgb) {
        uploadDynamicBuffer(gl, this.bufs.rgb, frame.rgb.subarray(0, n * 3));
      }
      this._setAttrEnabled(5, this.hasBorder);
      if (this.hasBorder && borderView) {
        uploadDynamicBuffer(gl, this.bufs.border, borderView);
      }
      this._setAttrEnabled(6, this.hasIr16);
      if (this.hasIr16) {
        uploadDynamicBuffer(gl, this.bufs.ir16, frame.ir16.subarray(0, n));
      }
      if (triRes.indexCount > 0) {
        uploadDynamicBuffer(gl, this.bufs.ibo, triRes.indices);
      }
      gl.bindVertexArray(null);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
    }

    this.count = n;
    this.indexCount = triRes.indexCount;
    this.triCount = triRes.triCount;
    this._syncKey = syncKey;
    return this.triCount;
  }

  _snapshotFrameIntoSlot(frame, slotIdx) {
    const slot = this._atomicSlots[slotIdx];
    const copyArr = (src, key) => {
      if (!src) return null;
      let dst = slot[key];
      if (!dst || dst.constructor !== src.constructor || dst.length < src.length) {
        dst = new src.constructor(src.length);
        slot[key] = dst;
      }
      dst.set(src);
      return dst.subarray(0, src.length);
    };
    const snap = {
      kind: frame.kind,
      magic: frame.magic,
      sensorId: frame.sensorId,
      frameId: frame.frameId,
      count: frame.count,
      gridW: frame.gridW,
      gridH: frame.gridH,
      stepU: frame.stepU,
      stepV: frame.stepV,
      isDemo: frame.isDemo,
      frameKey: frame.frameKey,
      positions: copyArr(frame.positions, 'positions'),
      u: copyArr(frame.u, 'u'),
      v: copyArr(frame.v, 'v'),
      depthMm: copyArr(frame.depthMm, 'depthMm'),
      noiseDeltaMm: copyArr(frame.noiseDeltaMm, 'noiseDeltaMm'),
      indices: copyArr(frame.indices, 'indices'),
      rgb: copyArr(frame.rgb, 'rgb'),
      ir16: copyArr(frame.ir16, 'ir16'),
      uv: copyArr(frame.uv, 'uv'),
      flags: copyArr(frame.flags, 'flags'),
      grid: frame.grid
        ? {
            width: frame.grid.width,
            height: frame.grid.height,
            indices: copyArr(frame.grid.indices, 'gridIndices'),
          }
        : null,
      texture: frame.texture,
    };
    return snap;
  }

  _enqueueAtomicTexture(frame, calib, opts, texKey = null) {
    const texture = frame && frame.texture;
    if (this._disposed || !texture || !texture.data || !texture.data.length) return;
    if (!this._canAsyncDecode()) return;
    const crop = (texture.crop && texture.crop.length >= 4)
      ? [texture.crop[0], texture.crop[1], texture.crop[2], texture.crop[3]]
      : [0, 0, 1, 1];
    // Pick the free slot not held by an in-flight decode or ready atomic frame.
    let slotIdx = 0;
    while (slotIdx === this._decodingSlot || slotIdx === this._readySlot) slotIdx++;
    const snapFrame = this._snapshotFrameIntoSlot(frame, slotIdx);
    this._texPending = {
      bytes: texture.data.slice(),
      crop,
      frame: snapFrame,
      calib,
      opts: opts ? { ...opts } : {},
      texKey,
      slotIdx,
    };
    this._texLastArrivalMs = nowMs();
    if (!this._texDecoding) this._decodeNextTexture();
  }

  applyTexture(texture, frameToken = undefined) {
    if (this._disposed || !texture || !texture.data || !texture.data.length) return;
    if (frameToken !== undefined) {
      if (this._lastTexFrameKey === frameToken) return;
      this._lastTexFrameKey = frameToken;
    }
    if (!this._canAsyncDecode()) return;
    const crop = (texture.crop && texture.crop.length >= 4)
      ? [texture.crop[0], texture.crop[1], texture.crop[2], texture.crop[3]]
      : [0, 0, 1, 1];
    this._texPending = {
      bytes: texture.data.slice(),
      crop,
      frame: null,
      calib: null,
      opts: null,
      texKey: frameToken ?? null,
      slotIdx: -1,
    };
    this._texLastArrivalMs = nowMs();
    if (!this._texDecoding) this._decodeNextTexture();
  }

  _decodeNextTexture() {
    if (this._disposed || !this._texPending) {
      this._texDecoding = false;
      this._decodingSlot = -1;
      return;
    }
    const pending = this._texPending;
    this._texPending = null;
    this._texDecoding = true;
    this._decodingSlot = pending.slotIdx;
    const epoch = this._texEpoch;

    const decodePromise = this._decodeJpeg
      ? Promise.resolve(this._decodeJpeg(pending.bytes, pending.crop)).then((res) =>
          (res && res.bitmap ? res.bitmap : res)
        )
      : createImageBitmap(new Blob([pending.bytes], { type: 'image/jpeg' }));

    decodePromise
      .then((bmp) => {
        if (this._decodingSlot === pending.slotIdx) this._decodingSlot = -1;
        if (pending.texKey !== null && this._inFlightTexKey === pending.texKey) {
          this._inFlightTexKey = null;
        }
        if (this._disposed || this._texEpoch !== epoch || !bmp) {
          if (bmp && typeof bmp.close === 'function') bmp.close();
          this._decodeNextTexture();
          return;
        }
        if (pending.frame) {
          // Stash decoded bitmap paired with its exact frame for atomic rAF commit.
          if (this._readyAtomic && this._readyAtomic.bitmap && typeof this._readyAtomic.bitmap.close === 'function') {
            this._readyAtomic.bitmap.close();
          }
          this._readySlot = pending.slotIdx;
          this._readyAtomic = {
            bitmap: bmp,
            crop: pending.crop,
            frame: pending.frame,
            calib: pending.calib,
            opts: pending.opts,
            epoch,
            slotIdx: pending.slotIdx,
          };
        } else {
          try {
            this._uploadBitmapSubImage(bmp, pending.crop);
          } finally {
            if (typeof bmp.close === 'function') bmp.close();
          }
        }
        this._decodeNextTexture();
      })
      .catch(() => {
        if (this._decodingSlot === pending.slotIdx) this._decodingSlot = -1;
        if (pending.texKey !== null && this._inFlightTexKey === pending.texKey) {
          this._inFlightTexKey = null;
        }
        this._decodeNextTexture();
      });
  }

  /**
   * Drop stale JPEG texture back to per-vertex RGB when geometry keeps arriving
   * without a fresh JPEG for longer than TEX_STALE_MS (1.5 s).
   * Pass `force = true` to expire even when paused on the same geometry frame.
   */
  checkTextureStale(now = nowMs(), force = false) {
    if (!this._hasTex || this._texDecoding || this._texPending || this._readyAtomic) return;
    if (now - this._texLastDecodeMs <= TEX_STALE_MS) return;
    if (force || this._lastGeomFrameMs > this._texLastArrivalMs) {
      this._hasTex = false;
    }
  }

  hasFreshTexture() {
    return Boolean(this._hasTex && this._tex);
  }

  clearTexture() {
    this._texPending = null;
    if (this._readyAtomic && this._readyAtomic.bitmap && typeof this._readyAtomic.bitmap.close === 'function') {
      this._readyAtomic.bitmap.close();
    }
    this._readyAtomic = null;
    this._readySlot = -1;
    this._inFlightTexKey = null;
    this._texEpoch++;
    this._hasTex = false;
    this._lastTexFrameKey = null;
  }

  drawBound() {
    if (this.indexCount <= 0) return;
    const gl = this.gl;
    if (this.kind === 'xyz') {
      gl.bindVertexArray(this.vaoXyz);
      gl.vertexAttrib1f(1, 0.0);
      gl.vertexAttrib1f(2, 0.0);
      if (!this.hasRgb) gl.vertexAttrib3f(3, 1.0, 1.0, 1.0);
      if (!this.hasUv) gl.vertexAttrib2f(4, 0.0, 0.0);
      if (!this.hasBorder) gl.vertexAttrib1f(5, 1.0);
      gl.vertexAttrib1f(6, 0.0);
    } else {
      gl.bindVertexArray(this.vaoDepth);
      if (!this.hasRgb) gl.vertexAttrib3f(3, 1.0, 1.0, 1.0);
      gl.vertexAttrib2f(4, 0.0, 0.0);
      if (!this.hasBorder) gl.vertexAttrib1f(5, 1.0);
      if (!this.hasIr16) gl.vertexAttrib1f(6, 0.0);
    }
    gl.drawElements(gl.TRIANGLES, this.indexCount, gl.UNSIGNED_INT, 0);
  }

  clear() {
    this.count = 0;
    this.indexCount = 0;
    this.triCount = 0;
    this._syncKey = null;
    this.clearTexture();
  }

  dispose() {
    this._disposed = true;
    this.clear();
    const gl = this.gl;
    if (this._tex) { gl.deleteTexture(this._tex); this._tex = null; }
    if (this.vaoDepth) { gl.deleteVertexArray(this.vaoDepth); this.vaoDepth = null; }
    if (this.vaoXyz) { gl.deleteVertexArray(this.vaoXyz); this.vaoXyz = null; }
    for (const k of Object.keys(this.bufs)) {
      deleteDynamicBuffer(gl, this.bufs[k]);
    }
    this._atomicSlots = null;
    this._scratch = null;
  }
}

// Reusable scene-world fusion pose arrays (zero per-frame allocation).
const _fusePos = new Float32Array(MAX_SHADER_SENSORS * 3);
const _fuseFwd = new Float32Array(MAX_SHADER_SENSORS * 3);

/**
 * Draw one batched mesh pass (0 = opaque base, 1 = MeshFusion blend) across `items`.
 * Each item: `{ renderer, sensorId, slotIndex, calib, xyTex, transforms, style, g2c? }`.
 */
export function drawMeshPass(gl, items, ctx, opts = DEFAULT_RENDER_OPTIONS, passKind = MESH_PASS_OPAQUE, fusionActive = false) {
  if (!items || items.length === 0) return;
  if (passKind === MESH_PASS_FUSION_BLEND && !fusionActive) return;

  // Collect drawable items and pack scene-world fusion slots (up to MAX_SHADER_SENSORS).
  const shellSep = opts.shellSeparation ?? 0.0;
  let fuseCount = 0;
  let any = false;
  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    const r = it.renderer;
    if (!r || r.indexCount <= 0 || (r.kind === 'depth' && !it.xyTex)) continue;
    any = true;
    if (fusionActive && fuseCount < MAX_SHADER_SENSORS) {
      const o = it.transforms.sensorOrigin;
      const f = it.transforms.sensorFwd;
      let ox = o[0], oy = o[1], oz = o[2];
      if (shellSep > 0.0001) {
        const pd = v3Norm([ox, 0, oz], [0, 0, 1]);
        ox += pd[0] * shellSep;
        oz += pd[2] * shellSep;
      }
      const k3 = fuseCount * 3;
      _fusePos[k3] = ox; _fusePos[k3 + 1] = oy; _fusePos[k3 + 2] = oz;
      _fuseFwd[k3] = f[0]; _fuseFwd[k3 + 1] = f[1]; _fuseFwd[k3 + 2] = f[2];
      fuseCount++;
    }
  }
  if (!any) return;
  const useFusion = Boolean(fusionActive && fuseCount >= 2);
  if (passKind === MESH_PASS_FUSION_BLEND && !useFusion) return;

  const P = getCachedProgram(gl, PROG_KEY, MESH_VS, MESH_FS);
  const u = P.u;
  const saved = captureDrawState(gl);
  const dummyTex = getDummyTexture(gl);

  try {
    gl.enable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE); // open depth-grid shells are double-sided
    if (passKind === MESH_PASS_OPAQUE) {
      gl.depthFunc(gl.LESS);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    } else {
      gl.depthFunc(gl.LEQUAL);
      gl.depthMask(false);
      gl.enable(gl.BLEND);
      gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    }

    gl.useProgram(P.prog);
    const colorModeIdx = COLOR_MODE_MAP[opts.colorMode] ?? 0;
    const captureMat = ctx.captureMat || IDENTITY_M4;
    const allowTex = colorModeIdx === 2 && opts.meshTextureEnabled !== false && !opts.irMode;

    if (u.uView != null) gl.uniformMatrix4fv(u.uView, false, ctx.view);
    if (u.uProj != null) gl.uniformMatrix4fv(u.uProj, false, ctx.proj);
    if (u.uCamPos != null) gl.uniform3f(u.uCamPos, ctx.camPos[0], ctx.camPos[1], ctx.camPos[2]);
    if (u.uColorMode != null) gl.uniform1i(u.uColorMode, colorModeIdx);
    if (u.uPass != null) gl.uniform1i(u.uPass, passKind);
    if (u.uTime != null) gl.uniform1f(u.uTime, ctx.time || 0.0);
    if (u.uColorTex != null) gl.uniform1i(u.uColorTex, 1);

    if (u.uFuseOn != null) gl.uniform1f(u.uFuseOn, useFusion ? 1.0 : 0.0);
    if (u.uFuseEps != null) gl.uniform1f(u.uFuseEps, Math.max(0.0, opts.fusionEps ?? 0.015));
    if (u.uFuseFeather != null) gl.uniform1f(u.uFuseFeather, Math.max(1.0, opts.fusionFeather ?? 6));
    if (u.uFuseAnglePow != null) gl.uniform1f(u.uFuseAnglePow, Math.max(0.01, opts.fusionAnglePow ?? 2.0));
    if (u.uFuseDebug != null) gl.uniform1f(u.uFuseDebug, opts.fusionDebug ? 1.0 : 0.0);
    if (u.uFuseFovCos != null) gl.uniform2f(u.uFuseFovCos, 0.80, 0.88);
    if (u.uFuseCount != null) gl.uniform1i(u.uFuseCount, useFusion ? fuseCount : 0);
    if (useFusion) {
      if (u.uFusePos != null) gl.uniform3fv(u.uFusePos, _fusePos);
      if (u.uFuseFwd != null) gl.uniform3fv(u.uFuseFwd, _fuseFwd);
    }

    bindLightingUniforms(gl, u, ctx.lighting);
    bindWorldMorphUniforms(gl, u, opts.worldMorph || null);
    bindDirectOutputUniforms(gl, u, ctx.directOutput, ctx.exposure ?? 1.0);

    let slot = 0;
    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      const r = it.renderer;
      if (!r || r.indexCount <= 0) continue;
      const isXyz = r.kind === 'xyz';
      if (!isXyz && !it.xyTex) continue;

      const selfSlot = (useFusion && slot < MAX_SHADER_SENSORS) ? slot : -1;
      slot++;

      bindUnprojectUniforms(gl, u, {
        isXyz,
        isDemo: r.isDemo,
        stepU: r.stepU,
        stepV: r.stepV,
        calib: it.calib,
        xyTex: it.xyTex,
        transforms: it.transforms,
        slotIndex: it.slotIndex,
        opts,
        captureMat,
        // Noise delta is already baked into smoothedDepth before triangulation.
        noiseScaleOverride: 0.0,
        assembleOverride: 1.0,
        texUnit: 0,
      });

      const canTex = allowTex && r.hasFreshTexture() &&
        (isXyz ? r.hasUv : Boolean(it.calib && it.calib.color));
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, canTex ? r._tex : dummyTex);
      if (u.uUseTex != null) gl.uniform1f(u.uUseTex, canTex ? 1.0 : 0.0);
      if (canTex && r._texAllocW > 0 && r._texAllocH > 0 && r._texContentW > 0 && r._texContentH > 0) {
        const sx = r._texContentW / r._texAllocW;
        const sy = r._texContentH / r._texAllocH;
        const mx = Math.max(0.0, (r._texContentW - 0.5) / r._texAllocW);
        const my = Math.max(0.0, (r._texContentH - 0.5) / r._texAllocH);
        if (u.uColorTexUvScale != null) gl.uniform2f(u.uColorTexUvScale, sx, sy);
        if (u.uColorTexUvMax != null) gl.uniform2f(u.uColorTexUvMax, mx, my);
      } else {
        if (u.uColorTexUvScale != null) gl.uniform2f(u.uColorTexUvScale, 1.0, 1.0);
        if (u.uColorTexUvMax != null) gl.uniform2f(u.uColorTexUvMax, 1.0, 1.0);
      }

      if (!isXyz && canTex) {
        bindColorUvUniforms(gl, u, it.calib, r._texCrop, it.g2c || computeGridToColor(it.calib));
      } else {
        bindColorUvUniforms(gl, u, null, null, null);
      }

      const col = resolveSensorColorLin(it.style, it.sensorId, it.slotIndex);
      if (u.uSensorColor != null) gl.uniform3f(u.uSensorColor, col[0], col[1], col[2]);
      if (u.uHasIr16 != null) gl.uniform1f(u.uHasIr16, r.hasIr16 ? 1.0 : 0.0);
      if (u.uFuseSelf != null) gl.uniform1i(u.uFuseSelf, selfSlot);
      if (u.uDepthRangeM != null) {
        const [dMin, dMax] = getDepthRampRange(opts, r.isDemo);
        gl.uniform2f(u.uDepthRangeM, dMin, dMax);
      }

      r.drawBound();
    }
  } finally {
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, null);
    gl.activeTexture(gl.TEXTURE0);
    restoreDrawState(gl, saved);
  }
}
