// Pure WebGL2 HDR 2-pass Gaussian-surfel (splat) renderer.
// - Pass A (opaque): core disc (radius uSplatCore) receded uSplatEps along the view ray.
// - Pass B (transparent, optional): windowed-Gaussian alpha disc at true depth (LEQUAL, depthMask false).
// - Per-point splatSize (metres) computed from local 4-neighbor grid spacing,
//   skipping neighbors across splatMaxEdge cuts so silhouette splats never balloon.
// - GPU-unprojects kind:'depth' (CPV3 / K4AS) via uXyTable; also supports kind:'xyz' (CPV1 / CPV2).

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
  UNPROJECT_UNIFORMS,
  bindDirectOutputUniforms,
  bindLightingUniforms,
} from '../shader_common.js';
import {
  DEFAULT_RENDER_OPTIONS,
  IDENTITY_M4,
  SURFACE_COLOR_GLSL,
  bindUnprojectUniforms,
  captureDrawState,
  ensureCellMap,
  getCachedProgram,
  getDepthClampMm,
  getDepthRampRange,
  getMaxPointSize,
  resolveFrameGrid,
  resolveSensorColorLin,
  restoreDrawState,
} from './frame_geom.js';

export const SPLAT_PASS_CORE = 0;
export const SPLAT_PASS_BLEND = 1;

export const SPLAT_VS = `${HEADER}
${COMMON_MATH}
${UNPROJECT_UNIFORMS}

layout(location = 0) in vec3 aUOrPos;       // depth: (u, 0, 0) uint16; xyz: p_cap float32x3
layout(location = 1) in float aV;           // depth: v uint16
layout(location = 2) in float aCleanMm;     // depth: depthMm uint16
layout(location = 3) in float aNoiseDeltaMm;// depth K4AS: int16 (disabled -> 0)
layout(location = 4) in vec3 aRgb;          // sRGB uint8 normalized (disabled -> 1,1,1)
layout(location = 5) in float aSplatSize;   // local 4-neighbor spacing in metres
layout(location = 6) in float aFlags;       // depth K4AS: uint8 (disabled -> 0)
layout(location = 7) in float aIr16;        // depth K4AS: uint16 (disabled -> 0)
layout(location = 8) in vec3 aNormal;       // depth K4AS: optical-space normal (disabled -> 0,0,-1)

uniform float uPreUnprojected;
uniform mat4 uCaptureMat;
uniform mat4 uView;
uniform mat4 uProj;
uniform vec3 uCamPos;
uniform int uPass;          // 0 = receded opaque core, 1 = Gaussian blend
uniform float uFlyingPixels;
uniform float uHasNormals;
uniform float uSplatScale;
uniform float uSplatAniso;
uniform float uSplatEps;
uniform float uSplatBlend;
uniform float uProjScale;
uniform float uDpr;
uniform float uMaxPointSize;

out vec3 vRgb;
out vec3 vWorldPos;
out vec3 vWorldNormal;
out vec2 vMeta; // x=zMeters, y=ir16
out vec3 vSplatFrame; // xy=minorAxis2D, z=invMinorScale

void main() {
  gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
  gl_PointSize = 0.0;
  vRgb = vec3(0.0);
  vWorldPos = vec3(0.0);
  vWorldNormal = vec3(0.0, 0.0, 1.0);
  vMeta = vec2(0.0);
  vSplatFrame = vec3(1.0, 0.0, 1.0);

  if (aSplatSize <= 0.0) return;
  int flags = int(aFlags + 0.5);
  if ((flags & 1) != 0 && uFlyingPixels < 0.5) return;

  vec3 pWorld;
  float zMeters;
  if (uPreUnprojected > 0.5) {
    pWorld = (uCaptureMat * vec4(aUOrPos, 1.0)).xyz;
    if (uShellSep > 0.0001) {
      vec3 pullDir = safeNormalize(vec3(uSensorOrigin.x, 0.0, uSensorOrigin.z), vec3(0.0, 0.0, 1.0));
      pWorld += pullDir * uShellSep;
    }
    zMeters = length(pWorld - uSensorOrigin);
  } else {
    if (!unprojectPoint(aUOrPos.x, aV, aCleanMm, aNoiseDeltaMm, pWorld, zMeters)) {
      return;
    }
  }

  vec4 mv = uView * vec4(pWorld, 1.0);
  if (uPass == 0 && uSplatBlend > 0.5 && uSplatEps > 0.0) {
    float len = length(mv.xyz);
    if (len > 1e-5) {
      mv.xyz *= (len + uSplatEps) / len;
    }
  }
  vec4 clip = uProj * mv;
  if (mv.z >= -0.02 || clip.w <= 0.02) return;

  float angStep = (uPreUnprojected > 0.5)
    ? clamp(zMeters * 0.0022, 0.003, 0.014)
    : (zMeters * max(uGridStep.x, uGridStep.y) / max(min(uFocal.x, uFocal.y), 120.0));
  float safeSize = clamp(aSplatSize, 0.002, max(angStep * 1.65, 0.010));
  float aniso = clamp(uSplatAniso, 0.0, 1.0);
  float maxDiamM = 0.024;
  float worldDiam = min(max(uSplatScale, 0.05) * safeSize, maxDiamM);
  float eyeZ = max(-mv.z, 0.05);
  float px = worldDiam * uProjScale / eyeZ;
  float maxPx = min(96.0 * uDpr, uMaxPointSize);
  gl_PointSize = clamp(px, min(1.0, maxPx), maxPx);
  gl_Position = clip;

  vec3 V = safeNormalize(uCamPos - pWorld, vec3(0.0, 0.0, 1.0));
  vec3 wn = V;
  if (uHasNormals > 0.5) {
    wn = safeNormalize(uR_d2w * aNormal, V);
    if (dot(wn, V) < 0.0) wn = -wn;
  }

  vec3 nView = safeNormalize(mat3(uView) * wn, vec3(0.0, 0.0, 1.0));
  vec2 tilt = vec2(nView.x, -nView.y);
  float tiltLen = length(tilt);
  vec2 minorDir = (tiltLen > 1e-4) ? (tilt / tiltLen) : vec2(1.0, 0.0);
  float cosTilt = clamp(abs(nView.z), 0.55, 1.0);
  float invMinor = mix(1.0, 1.0 / cosTilt, aniso * 0.80);

  vRgb = srgbToLinear(aRgb);
  vWorldPos = pWorld;
  vWorldNormal = wn;
  vMeta = vec2(zMeters, aIr16);
  vSplatFrame = vec3(minorDir, invMinor);
}
`;

export const SPLAT_FS = `${HEADER}
${COMMON_MATH}
${COLOR_MODE_GLSL}
${LIGHTING_GLSL}
${SURFACE_COLOR_GLSL}
${DIRECT_OUT_GLSL}

uniform vec3 uCamPos;
uniform vec3 uSensorColor;
uniform int uColorMode;
uniform int uPass;
uniform float uHasIr16;
uniform float uTime;
uniform vec2 uDepthRangeM;
uniform float uSplatSharp;
uniform float uSplatCore;

in vec3 vRgb;
in vec3 vWorldPos;
in vec3 vWorldNormal;
in vec2 vMeta;
in vec3 vSplatFrame;

out vec4 fragColor;

void main() {
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  vec2 minorDir = vSplatFrame.xy;
  vec2 majorDir = vec2(-minorDir.y, minorDir.x);
  float alongMinor = dot(c, minorDir) * vSplatFrame.z;
  float alongMajor = dot(c, majorDir);
  float r2 = alongMinor * alongMinor + alongMajor * alongMajor;

  float alpha = 1.0;
  if (uPass == 0) {
    float core = clamp(uSplatCore, 0.05, 1.0);
    if (r2 > core * core) discard;
  } else {
    if (r2 > 1.0) discard;
    float sharp = max(uSplatSharp, 0.05);
    float e1 = exp(-sharp);
    alpha = clamp((exp(-sharp * r2) - e1) / max(1.0 - e1, 1e-5), 0.0, 1.0);
    if (alpha <= 0.001) discard;
  }

  vec3 V = safeNormalize(uCamPos - vWorldPos, vec3(0.0, 0.0, 1.0));
  vec3 wn = safeNormalize(vWorldNormal, V);
  vec3 Lkey = safeNormalize(vec3(0.45, 0.78, 0.44), vec3(0.0, 1.0, 0.0));
  float ndotl = clamp(dot(wn, Lkey), 0.0, 1.0);

  vec3 col = evalSurfaceColor(
    uColorMode,
    vRgb,
    uSensorColor,
    vWorldPos,
    wn,
    V,
    vMeta.x,
    uDepthRangeM,
    vMeta.y,
    uHasIr16,
    uTime,
    ndotl
  );
  fragColor = vec4(encodeSceneColor(col), alpha);
}
`;

/**
 * Compute per-point local 4-neighbor spacing (metres) for Gaussian surfels.
 * Neighbors further than `maxEdge` are ignored (depth cut) so silhouette splats
 * never balloon. Skipped flying/invalid points receive `0` (culled in SPLAT_VS).
 * Isolated valid points receive the frame's mean spacing (fallback 0.01 m).
 * Clears only touched entries of `cellMap` (O(count)).
 */
export function computeSplatSizes({
  kind = null,
  count,
  indices,
  gridW,
  gridH,
  maxEdge = 0.08,
  depthMm = null,
  positions = null,
  calib = null,
  stepU = 1,
  stepV = 1,
  flags = null,
  skipFlying = false,
  noiseDeltaMm = null,
  noiseScale = 0,
  depthRangeMm = null,
  out = null,
  scratch = null,
  cellMap = null,
  cellMapPopulated = false,
}) {
  const FALLBACK = 0.01;
  if (!(count > 0)) return new Float32Array(0);
  const sizes = (out && out.length >= count)
    ? out
    : (scratch && scratch.sizes && scratch.sizes.length >= count
      ? scratch.sizes
      : new Float32Array(count));
  if (!out && scratch) scratch.sizes = sizes;

  const isXyz = kind === 'xyz' || (!depthMm && Boolean(positions));
  if (!indices || !(gridW > 0) || !(gridH > 0)) {
    sizes.fill(Math.min(FALLBACK, maxEdge > 0 ? maxEdge : FALLBACK), 0, count);
    return sizes.subarray(0, count);
  }

  const total = gridW * gridH;
  const maxE = maxEdge > 0 ? maxEdge : 0.08;
  const maxE2 = maxE * maxE;
  const ownsCell = !cellMapPopulated;
  const cell = (cellMap && cellMap.length >= total) ? cellMap : ensureCellMap(scratch, total);

  if (isXyz) {
    if (ownsCell) {
      for (let k = 0; k < count; k++) {
        const gi = indices[k];
        if (gi >= 0 && gi < total) cell[gi] = k;
      }
    }
    let sum = 0;
    let valid = 0;
    for (let k = 0; k < count; k++) {
      const gi = indices[k];
      if (gi < 0 || gi >= total) { sizes[k] = -1; continue; }
      const u = gi % gridW;
      const k3 = k * 3;
      const x = positions[k3], y = positions[k3 + 1], z = positions[k3 + 2];
      let best = 0;
      if (u > 0) {
        const j = cell[gi - 1];
        if (j >= 0) {
          const j3 = j * 3;
          const dx = positions[j3] - x, dy = positions[j3 + 1] - y, dz = positions[j3 + 2] - z;
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 <= maxE2 && d2 > best) best = d2;
        }
      }
      if (u + 1 < gridW) {
        const j = cell[gi + 1];
        if (j >= 0) {
          const j3 = j * 3;
          const dx = positions[j3] - x, dy = positions[j3 + 1] - y, dz = positions[j3 + 2] - z;
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 <= maxE2 && d2 > best) best = d2;
        }
      }
      if (gi >= gridW) {
        const j = cell[gi - gridW];
        if (j >= 0) {
          const j3 = j * 3;
          const dx = positions[j3] - x, dy = positions[j3 + 1] - y, dz = positions[j3 + 2] - z;
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 <= maxE2 && d2 > best) best = d2;
        }
      }
      if (gi + gridW < total) {
        const j = cell[gi + gridW];
        if (j >= 0) {
          const j3 = j * 3;
          const dx = positions[j3] - x, dy = positions[j3 + 1] - y, dz = positions[j3 + 2] - z;
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 <= maxE2 && d2 > best) best = d2;
        }
      }
      if (best > 0) {
        const s = Math.sqrt(best);
        sizes[k] = s;
        sum += s;
        valid++;
      } else {
        sizes[k] = -1; // isolated valid point -> fill with mean
      }
    }
    const mean = valid > 0 ? sum / valid : Math.min(FALLBACK, maxE);
    for (let k = 0; k < count; k++) {
      if (sizes[k] < 0) sizes[k] = mean;
    }
    if (ownsCell) {
      for (let k = 0; k < count; k++) {
        const gi = indices[k];
        if (gi >= 0 && gi < total) cell[gi] = -1;
      }
    }
    return sizes.subarray(0, count);
  }

  // Depth-grid fast path (uses xyTable ray vectors when available, else step/fx,fy).
  const su = Math.max(1, stepU || 1);
  const sv = Math.max(1, stepV || 1);
  const xyTable = calib && calib.xyTable ? calib.xyTable : null;
  const xy = xyTable ? xyTable.xy : null;
  const xyW = xyTable ? xyTable.width : 0;
  const xyH = xyTable ? xyTable.height : 0;
  const dCal = calib && calib.depth ? calib.depth : null;
  const invFx = su / Math.max(dCal ? dCal.fx : 504.0, 1.0);
  const invFy = sv / Math.max(dCal ? dCal.fy : 504.0, 1.0);
  const hasNoise = Boolean(noiseDeltaMm && noiseScale !== 0 && noiseDeltaMm.length >= count);
  const minMm = depthRangeMm ? depthRangeMm[0] : 1;
  const maxMm = depthRangeMm ? depthRangeMm[1] : 65535;

  if (ownsCell) {
    for (let k = 0; k < count; k++) {
      if (skipFlying && flags && (flags[k] & 1)) continue;
      if (!(depthMm[k] > 0.5)) continue;
      const gi = indices[k];
      if (gi >= 0 && gi < total) cell[gi] = k;
    }
  }

  const readZ = (idx) => {
    let zm = depthMm[idx];
    if (hasNoise) {
      zm += noiseDeltaMm[idx] * noiseScale;
      if (zm < minMm) zm = minMm;
      else if (zm > maxMm) zm = maxMm;
    }
    return zm * 0.001;
  };

  let sum = 0;
  let valid = 0;
  for (let k = 0; k < count; k++) {
    if ((skipFlying && flags && (flags[k] & 1)) || !(depthMm[k] > 0.5)) {
      sizes[k] = 0;
      continue;
    }
    const gi = indices[k];
    if (gi < 0 || gi >= total) {
      sizes[k] = 0;
      continue;
    }
    const u = gi % gridW;
    const v = (gi - u) / gridW;
    const zk = readZ(k);
    let best = 0;

    if (xy) {
      let ix = (u * su + 0.5) | 0;
      let iy = (v * sv + 0.5) | 0;
      if (ix < 0) ix = 0; else if (ix >= xyW) ix = xyW - 1;
      if (iy < 0) iy = 0; else if (iy >= xyH) iy = xyH - 1;
      const o4 = (iy * xyW + ix) * 4;
      if (xy[o4 + 2] < 0.5) {
        sizes[k] = 0;
        continue;
      }
      const px = xy[o4] * zk;
      const py = xy[o4 + 1] * zk;

      for (let dir = 0; dir < 4; dir++) {
        let j = -1;
        let nu = u;
        let nv = v;
        if (dir === 0 && u > 0) { j = cell[gi - 1]; nu = u - 1; }
        else if (dir === 1 && u + 1 < gridW) { j = cell[gi + 1]; nu = u + 1; }
        else if (dir === 2 && v > 0) { j = cell[gi - gridW]; nv = v - 1; }
        else if (dir === 3 && v + 1 < gridH) { j = cell[gi + gridW]; nv = v + 1; }
        if (j < 0) continue;
        const zj = readZ(j);
        const dz = zj - zk;
        if (dz < -maxE || dz > maxE) continue;
        let nix = (nu * su + 0.5) | 0;
        let niy = (nv * sv + 0.5) | 0;
        if (nix < 0) nix = 0; else if (nix >= xyW) nix = xyW - 1;
        if (niy < 0) niy = 0; else if (niy >= xyH) niy = xyH - 1;
        const no4 = (niy * xyW + nix) * 4;
        if (xy[no4 + 2] < 0.5) continue;
        const dx = xy[no4] * zj - px;
        const dy = xy[no4 + 1] * zj - py;
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 <= maxE2 && d2 > best) best = d2;
      }
    } else {
      const dx = zk * invFx;
      const dy = zk * invFy;
      const dx2 = dx * dx;
      const dy2 = dy * dy;
      if (u > 0) {
        const j = cell[gi - 1];
        if (j >= 0) {
          const dz = readZ(j) - zk;
          const d2 = dx2 + dz * dz;
          if (d2 <= maxE2 && d2 > best) best = d2;
        }
      }
      if (u + 1 < gridW) {
        const j = cell[gi + 1];
        if (j >= 0) {
          const dz = readZ(j) - zk;
          const d2 = dx2 + dz * dz;
          if (d2 <= maxE2 && d2 > best) best = d2;
        }
      }
      if (v > 0) {
        const j = cell[gi - gridW];
        if (j >= 0) {
          const dz = readZ(j) - zk;
          const d2 = dy2 + dz * dz;
          if (d2 <= maxE2 && d2 > best) best = d2;
        }
      }
      if (v + 1 < gridH) {
        const j = cell[gi + gridW];
        if (j >= 0) {
          const dz = readZ(j) - zk;
          const d2 = dy2 + dz * dz;
          if (d2 <= maxE2 && d2 > best) best = d2;
        }
      }
    }

    if (best > 0) {
      let s = Math.sqrt(best);
      // Cap grazing-angle round surfels to 3x the local pixel footprint so
      // silhouette edges never balloon into giant overlapping puffs.
      const nom = zk * Math.max(invFx, invFy);
      if (nom > 0) {
        const cap = nom * 3.0;
        if (s > cap) s = cap;
      }
      sizes[k] = s;
      sum += s;
      valid++;
    } else {
      sizes[k] = -1; // isolated valid point -> fill with mean or nominal
    }
  }

  const mean = valid > 0 ? sum / valid : 0;
  for (let k = 0; k < count; k++) {
    if (sizes[k] < 0) {
      if (mean > 0) {
        sizes[k] = mean;
      } else {
        const nom = readZ(k) * Math.max(invFx, invFy);
        sizes[k] = Math.min(nom > 0 ? nom : FALLBACK, maxE);
      }
    }
  }

  if (ownsCell) {
    for (let k = 0; k < count; k++) {
      const gi = indices[k];
      if (gi >= 0 && gi < total) cell[gi] = -1;
    }
  }
  return sizes.subarray(0, count);
}

// ---------------------------------------------------------------------------
// Per-sensor SplatCloudRenderer
// ---------------------------------------------------------------------------

const PROG_KEY = 'crypt_splats_v1';

export class SplatCloudRenderer {
  constructor(gl) {
    this.gl = gl;
    this.count = 0;
    this.kind = 'depth';
    this.isDemo = false;
    this.stepU = 1;
    this.stepV = 1;
    this.hasNoise = false;
    this.hasRgb = false;
    this.hasFlags = false;
    this.hasIr16 = false;
    this.hasNormals = false;
    this._syncKey = null;

    this._scratch = { cellMap: null, indices: null, sizes: null };

    this.bufs = {
      u: createDynamicBuffer(gl),
      v: createDynamicBuffer(gl),
      depthMm: createDynamicBuffer(gl),
      noiseDeltaMm: createDynamicBuffer(gl),
      pos: createDynamicBuffer(gl),
      rgb: createDynamicBuffer(gl),
      size: createDynamicBuffer(gl),
      flags: createDynamicBuffer(gl),
      ir16: createDynamicBuffer(gl),
      normals: createDynamicBuffer(gl),
    };

    this.vaoDepth = gl.createVertexArray();
    gl.bindVertexArray(this.vaoDepth);
    this._ptr(0, this.bufs.u, 1, gl.UNSIGNED_SHORT, false, true);
    this._ptr(1, this.bufs.v, 1, gl.UNSIGNED_SHORT, false, true);
    this._ptr(2, this.bufs.depthMm, 1, gl.UNSIGNED_SHORT, false, true);
    this._ptr(3, this.bufs.noiseDeltaMm, 1, gl.SHORT, false, false);
    this._ptr(4, this.bufs.rgb, 3, gl.UNSIGNED_BYTE, true, false);
    this._ptr(5, this.bufs.size, 1, gl.FLOAT, false, true);
    this._ptr(6, this.bufs.flags, 1, gl.UNSIGNED_BYTE, false, false);
    this._ptr(7, this.bufs.ir16, 1, gl.UNSIGNED_SHORT, false, false);
    this._ptr(8, this.bufs.normals, 3, gl.FLOAT, false, false);

    this.vaoXyz = gl.createVertexArray();
    gl.bindVertexArray(this.vaoXyz);
    this._ptr(0, this.bufs.pos, 3, gl.FLOAT, false, true);
    gl.disableVertexAttribArray(1);
    gl.disableVertexAttribArray(2);
    gl.disableVertexAttribArray(3);
    this._ptr(4, this.bufs.rgb, 3, gl.UNSIGNED_BYTE, true, false);
    this._ptr(5, this.bufs.size, 1, gl.FLOAT, false, true);
    gl.disableVertexAttribArray(6);
    gl.disableVertexAttribArray(7);
    gl.disableVertexAttribArray(8);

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

  uploadFrame(frame, calib = null, opts = {}) {
    const {
      maxEdge = 0.08,
      skipFlying = false,
      noiseScale = 1.0,
      syncKey = null,
    } = opts;
    if (syncKey !== null && this._syncKey === syncKey) return this.count;

    const gl = this.gl;
    if (!frame || !(frame.count > 0)) {
      this.count = 0;
      this._syncKey = syncKey;
      return 0;
    }

    const grid = resolveFrameGrid(frame, this._scratch);
    if (!grid) {
      this.count = 0;
      this._syncKey = syncKey;
      return 0;
    }

    const n = frame.count | 0;
    this.isDemo = Boolean(frame.isDemo);

    if (frame.kind === 'xyz') {
      if (!frame.positions || frame.positions.length < n * 3) {
        this.count = 0;
        this._syncKey = syncKey;
        return 0;
      }
      this.kind = 'xyz';
      this.stepU = 1;
      this.stepV = 1;
      this.hasNoise = false;
      this.hasFlags = false;
      this.hasIr16 = false;
      this.hasNormals = false;
      this.hasRgb = Boolean(frame.rgb && frame.rgb.length >= n * 3);

      const sizes = computeSplatSizes({
        kind: 'xyz',
        count: n,
        indices: grid.indices,
        gridW: grid.width,
        gridH: grid.height,
        maxEdge,
        positions: frame.positions,
        scratch: this._scratch,
      });

      gl.bindVertexArray(this.vaoXyz);
      uploadDynamicBuffer(gl, this.bufs.pos, frame.positions.subarray(0, n * 3));
      uploadDynamicBuffer(gl, this.bufs.size, sizes);
      this._setAttrEnabled(4, this.hasRgb);
      if (this.hasRgb) {
        uploadDynamicBuffer(gl, this.bufs.rgb, frame.rgb.subarray(0, n * 3));
      }
      gl.bindVertexArray(null);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
      this.count = n;
      this._syncKey = syncKey;
      return n;
    }

    if (!frame.u || !frame.v || !frame.depthMm ||
        frame.u.length < n || frame.v.length < n || frame.depthMm.length < n) {
      this.count = 0;
      this._syncKey = syncKey;
      return 0;
    }
    this.kind = 'depth';
    this.stepU = Math.max(1, frame.stepU || 1);
    this.stepV = Math.max(1, frame.stepV || 1);
    this.hasNoise = Boolean(frame.noiseDeltaMm && frame.noiseDeltaMm.length >= n);
    this.hasRgb = Boolean(frame.rgb && frame.rgb.length >= n * 3);
    this.hasFlags = Boolean(frame.flags && frame.flags.length >= n);
    this.hasIr16 = Boolean(frame.ir16 && frame.ir16.length >= n);
    this.hasNormals = Boolean(frame.normals && frame.normals.length >= n * 3);

    const sizes = computeSplatSizes({
      kind: 'depth',
      count: n,
      indices: grid.indices,
      gridW: grid.width,
      gridH: grid.height,
      maxEdge,
      depthMm: frame.depthMm,
      calib,
      stepU: this.stepU,
      stepV: this.stepV,
      flags: frame.flags,
      skipFlying,
      noiseDeltaMm: frame.noiseDeltaMm,
      noiseScale,
      depthRangeMm: getDepthClampMm(this.isDemo),
      scratch: this._scratch,
    });

    gl.bindVertexArray(this.vaoDepth);
    uploadDynamicBuffer(gl, this.bufs.u, frame.u.subarray(0, n));
    uploadDynamicBuffer(gl, this.bufs.v, frame.v.subarray(0, n));
    uploadDynamicBuffer(gl, this.bufs.depthMm, frame.depthMm.subarray(0, n));
    uploadDynamicBuffer(gl, this.bufs.size, sizes);

    this._setAttrEnabled(3, this.hasNoise);
    if (this.hasNoise) {
      uploadDynamicBuffer(gl, this.bufs.noiseDeltaMm, frame.noiseDeltaMm.subarray(0, n));
    }
    this._setAttrEnabled(4, this.hasRgb);
    if (this.hasRgb) {
      uploadDynamicBuffer(gl, this.bufs.rgb, frame.rgb.subarray(0, n * 3));
    }
    this._setAttrEnabled(6, this.hasFlags);
    if (this.hasFlags) {
      uploadDynamicBuffer(gl, this.bufs.flags, frame.flags.subarray(0, n));
    }
    this._setAttrEnabled(7, this.hasIr16);
    if (this.hasIr16) {
      uploadDynamicBuffer(gl, this.bufs.ir16, frame.ir16.subarray(0, n));
    }
    this._setAttrEnabled(8, this.hasNormals);
    if (this.hasNormals) {
      uploadDynamicBuffer(gl, this.bufs.normals, frame.normals.subarray(0, n * 3));
    }

    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    this.count = n;
    this._syncKey = syncKey;
    return n;
  }

  drawBound() {
    if (this.count <= 0) return;
    const gl = this.gl;
    if (this.kind === 'xyz') {
      gl.bindVertexArray(this.vaoXyz);
      gl.vertexAttrib1f(1, 0.0);
      gl.vertexAttrib1f(2, 0.0);
      gl.vertexAttrib1f(3, 0.0);
      if (!this.hasRgb) gl.vertexAttrib3f(4, 1.0, 1.0, 1.0);
      gl.vertexAttrib1f(6, 0.0);
      gl.vertexAttrib1f(7, 0.0);
      gl.vertexAttrib3f(8, 0.0, 0.0, -1.0);
    } else {
      gl.bindVertexArray(this.vaoDepth);
      if (!this.hasNoise) gl.vertexAttrib1f(3, 0.0);
      if (!this.hasRgb) gl.vertexAttrib3f(4, 1.0, 1.0, 1.0);
      if (!this.hasFlags) gl.vertexAttrib1f(6, 0.0);
      if (!this.hasIr16) gl.vertexAttrib1f(7, 0.0);
      if (!this.hasNormals) gl.vertexAttrib3f(8, 0.0, 0.0, -1.0);
    }
    gl.drawArrays(gl.POINTS, 0, this.count);
  }

  clear() {
    this.count = 0;
    this._syncKey = null;
  }

  dispose() {
    const gl = this.gl;
    this.count = 0;
    this._syncKey = null;
    if (this.vaoDepth) { gl.deleteVertexArray(this.vaoDepth); this.vaoDepth = null; }
    if (this.vaoXyz) { gl.deleteVertexArray(this.vaoXyz); this.vaoXyz = null; }
    for (const k of Object.keys(this.bufs)) {
      deleteDynamicBuffer(gl, this.bufs[k]);
    }
    this._scratch = null;
  }
}

/**
 * Draw one batched splat pass (0 = receded opaque core, 1 = Gaussian blend).
 * Each item: `{ renderer, sensorId, slotIndex, calib, xyTex, transforms, style }`.
 */
export function drawSplatPass(gl, items, ctx, opts = DEFAULT_RENDER_OPTIONS, passKind = SPLAT_PASS_CORE) {
  if (!items || items.length === 0) return;
  const blendOn = opts.splatBlend !== false;
  if (passKind === SPLAT_PASS_BLEND && !blendOn) return;

  let any = false;
  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    if (it.renderer && it.renderer.count > 0 && (it.renderer.kind === 'xyz' || it.xyTex)) {
      any = true;
      break;
    }
  }
  if (!any) return;

  const P = getCachedProgram(gl, PROG_KEY, SPLAT_VS, SPLAT_FS);
  const u = P.u;
  const saved = captureDrawState(gl);

  try {
    gl.enable(gl.DEPTH_TEST);
    if (passKind === SPLAT_PASS_CORE) {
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
    const dpr = Math.max(ctx.dpr || 1, 0.5);

    if (u.uView != null) gl.uniformMatrix4fv(u.uView, false, ctx.view);
    if (u.uProj != null) gl.uniformMatrix4fv(u.uProj, false, ctx.proj);
    if (u.uCamPos != null) gl.uniform3f(u.uCamPos, ctx.camPos[0], ctx.camPos[1], ctx.camPos[2]);
    if (u.uColorMode != null) gl.uniform1i(u.uColorMode, colorModeIdx);
    if (u.uPass != null) gl.uniform1i(u.uPass, passKind);
    if (u.uFlyingPixels != null) gl.uniform1f(u.uFlyingPixels, opts.flyingPixels === false ? 0.0 : 1.0);
    if (u.uSplatScale != null) gl.uniform1f(u.uSplatScale, opts.splatScale ?? 2.0);
    if (u.uSplatEps != null) gl.uniform1f(u.uSplatEps, Math.max(0.0, opts.splatEps ?? 0.015));
    if (u.uSplatBlend != null) gl.uniform1f(u.uSplatBlend, blendOn ? 1.0 : 0.0);
    if (u.uSplatSharp != null) gl.uniform1f(u.uSplatSharp, opts.splatSharp ?? 3.5);
    if (u.uSplatCore != null) gl.uniform1f(u.uSplatCore, opts.splatCore ?? 0.55);
    if (u.uProjScale != null) gl.uniform1f(u.uProjScale, ctx.projScale);
    if (u.uDpr != null) gl.uniform1f(u.uDpr, dpr);
    if (u.uMaxPointSize != null) gl.uniform1f(u.uMaxPointSize, getMaxPointSize(gl));
    if (u.uTime != null) gl.uniform1f(u.uTime, ctx.time || 0.0);

    bindLightingUniforms(gl, u, ctx.lighting);
    if (u.uSplatAniso != null) gl.uniform1f(u.uSplatAniso, opts.splatAniso ?? 0.0);
    bindDirectOutputUniforms(gl, u, ctx.directOutput, ctx.exposure ?? 1.0);

    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      const r = it.renderer;
      if (!r || r.count <= 0) continue;
      const isXyz = r.kind === 'xyz';
      if (!isXyz && !it.xyTex) continue;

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
        assembleOverride: 1.0,
        texUnit: 0,
      });

      const col = resolveSensorColorLin(it.style, it.sensorId, it.slotIndex);
      if (u.uSensorColor != null) gl.uniform3f(u.uSensorColor, col[0], col[1], col[2]);
      if (u.uHasNormals != null) gl.uniform1f(u.uHasNormals, r.hasNormals ? 1.0 : 0.0);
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
