// Shared pure-JS geometry, transform, GL-state, and program-cache helpers for
// the WebGL2 HDR subject and environment renderers.
// Intentionally independent of ../../protocol/ so renderers stay source-agnostic.

import {
  clamp,
  composeDepthToWorld,
  composeGridToWorld,
  m3FromM4,
  m4FromRtRowMajor,
  m4Identity,
  m4Mul,
  v3Norm,
} from '../math3d.js';
import { getSensorStyle } from '../palette.js';
import { createProgram, restoreDefaultDrawState } from '../gl_utils.js';

export const IDENTITY_M4 = m4Identity();

export const DEFAULT_RENDER_OPTIONS = Object.freeze({
  renderMode: 'points',
  colorMode: 'sensor',
  pointSize: 1.0,
  cloudAsParticles: false,
  shellSeparation: 0.0,
  unprojection: 'brown-conrady',
  noiseScale: 1.0,
  flyingPixels: true,
  beamIntensity: 1.0,
  assemble: 1.0,
  wavePhase: 0.0,
  irMode: false,
  meshTextureEnabled: true,
  // Mesh & fusion
  meshMaxEdge: 0.08,
  meshSmoothing: 1,
  fusionEnabled: false,
  fusionEps: 0.015,
  fusionFeather: 6,
  fusionAnglePow: 2.0,
  fusionDebug: false,
  // Splats
  splatScale: 2.0,
  splatEps: 0.015,
  splatSharp: 3.5,
  splatCore: 0.55,
  splatMaxEdge: 0.08,
  splatBlend: true,
  // Voxels
  voxelSize: 0.012,
  voxelFill: 1.5,
  voxelFaceShade: 0.5,
  // Persist
  persistPosEase: 12.0,
  persistColorEase: 10.0,
  persistSnap: 0.12,
  persistAcquire: 14.0,
  persistFade: 2.5,
  persistMinConf: 0.05,
  persistBlend: 'normal',
  // Repellers (world space, up to 2; repelStrength is push distance in metres)
  repellers: [],
  repelRadius: 0.18,
  repelStrength: 0.0,
  // Depth ramp range (metres)
  depthMinM: 0.8,
  depthMaxM: 3.5,
});

// Shared linear-HDR surface color-mode evaluation for mesh, splats, voxels, and persist.
// Requires COMMON_MATH, COLOR_MODE_GLSL, and LIGHTING_GLSL to be included beforehand.
// `linRgb` MUST already be decoded from sRGB to linear once via srgbToLinear().
export const SURFACE_COLOR_GLSL = `
vec3 evalSurfaceColor(
  int colorMode,
  vec3 linRgb,
  vec3 sensorCol,
  vec3 wp,
  vec3 wn,
  vec3 V,
  float zMeters,
  vec2 depthRangeM,
  float ir16,
  float hasIr16,
  float timeSec,
  float ndotl
) {
  if (colorMode == 2) {
    return applyCaptureLighting(linRgb, wp, wn, ndotl);
  }

  vec3 n = safeNormalize(wn, V);
  float ndv = clamp(abs(dot(n, V)), 0.0, 1.0);
  vec3 Lkey = safeNormalize(vec3(0.45, 0.78, 0.44), vec3(0.0, 1.0, 0.0));
  vec3 Lfill = safeNormalize(vec3(-0.70, 0.35, 0.62), vec3(0.0, 1.0, 0.0));
  vec3 Hkey = safeNormalize(Lkey + V, n);
  float ndlKey = clamp(dot(n, Lkey), 0.0, 1.0);
  float ndlFill = clamp(dot(n, Lfill), 0.0, 1.0);
  float ndh = clamp(dot(n, Hkey), 0.0, 1.0);
  float hemi = 0.5 + 0.5 * n.y;
  float fresnel = pow(max(1.0 - ndv, 1e-6), 2.5);
  float spec = pow(max(ndh, 1e-6), 22.0);

  float luma = dot(linRgb, vec3(0.2126, 0.7152, 0.0722));
  float irNorm = (hasIr16 > 0.5)
    ? clamp(sqrt(max(ir16, 0.0) / 10500.0), 0.0, 1.25)
    : clamp(0.45 + 0.65 * sqrt(max(luma, 0.0)), 0.35, 1.15);
  float shade = (0.14 + 0.16 * hemi + 0.68 * ndlKey + 0.14 * ndlFill) *
                (0.32 + 0.78 * irNorm);
  float roomGain = uRoomBrightness * evalRoomFactor() + evalSpotAndFlash(wp, n);

  if (colorMode == 0) {
    vec3 rimCol = mix(sensorCol, vec3(0.90, 0.96, 1.0), 0.26);
    vec3 col = sensorCol * (shade * 1.05) +
               rimCol * (fresnel * 0.72 * (0.40 + 0.60 * irNorm)) +
               mix(sensorCol, vec3(1.0), 0.42) * (spec * 0.24);
    return col * roomGain;
  }
  if (colorMode == 1) {
    vec3 ice = vec3(0.11, 0.62, 0.98);
    vec3 holoBase = mix(ice, sensorCol, 0.15);
    float scan = 0.94 + 0.06 * sin(wp.y * 34.0 - timeSec * 2.2);
    float bandPos = fract(wp.y * 0.42 - timeSec * 0.14) - 0.5;
    float band = exp(-(bandPos * bandPos) / 0.0038);
    vec3 rimIce = vec3(0.68, 0.93, 1.0);
    vec3 col = holoBase * (shade * 1.05 * scan) +
               rimIce * (fresnel * 0.76 + spec * 0.26 + band * 0.24);
    return col * roomGain;
  }
  if (colorMode == 3) {
    float span = max(depthRangeM.y - depthRangeM.x, 1e-3);
    float dt = clamp((zMeters - depthRangeM.x) / span, 0.0, 1.0);
    vec3 dc = depthRampLinear(dt);
    float dShade = 0.52 + 0.56 * (0.35 + 0.45 * ndlKey + 0.20 * hemi);
    vec3 col = dc * (dShade * 1.05) + mix(dc, vec3(1.0), 0.3) * (fresnel * 0.18);
    return col * roomGain;
  }
  // colorMode == 4: IR (850 nm IR16 when available, else linear luminance of streamed IR grey).
  if (hasIr16 > 0.5) {
    float g = clamp(sqrt(max(ir16, 0.0) / 9800.0), 0.0, 1.3);
    float lum = pow(max(g, 1e-6), 1.55) * 1.04;
    return vec3(0.90, 0.95, 1.0) * (lum + fresnel * 0.08) * roomGain;
  }
  return applyCaptureLighting(vec3(0.90, 0.95, 1.0) * luma, wp, n, ndotl);
}
`;

// ---------------------------------------------------------------------------
// Per-context shared program, dummy texture, and capability caches
// ---------------------------------------------------------------------------

const _programCache = new WeakMap();
const _dummyTexCache = new WeakMap();
const _maxPointSizeCache = new WeakMap();
const _maxTexSizeCache = new WeakMap();

export function getCachedProgram(gl, key, vsSrc, fsSrc) {
  let map = _programCache.get(gl);
  if (!map) {
    map = new Map();
    _programCache.set(gl, map);
  }
  const existing = map.get(key);
  if (existing && (typeof gl.isProgram !== 'function' || gl.isProgram(existing.prog))) {
    return existing;
  }
  const created = createProgram(gl, key, vsSrc, fsSrc);
  map.set(key, created);
  return created;
}

export function getDummyTexture(gl) {
  const existing = _dummyTexCache.get(gl);
  if (existing && (typeof gl.isTexture !== 'function' || gl.isTexture(existing))) {
    return existing;
  }
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  gl.texImage2D(
    gl.TEXTURE_2D,
    0,
    gl.RGBA8,
    1,
    1,
    0,
    gl.RGBA,
    gl.UNSIGNED_BYTE,
    new Uint8Array([0, 0, 0, 255])
  );
  gl.bindTexture(gl.TEXTURE_2D, null);
  _dummyTexCache.set(gl, tex);
  return tex;
}

export function getMaxPointSize(gl) {
  let v = _maxPointSizeCache.get(gl);
  if (v !== undefined) return v;
  const range = gl.getParameter(gl.ALIASED_POINT_SIZE_RANGE);
  v = range && Number.isFinite(range[1]) && range[1] > 0 ? range[1] : 64.0;
  _maxPointSizeCache.set(gl, v);
  return v;
}

export function getMaxTextureSize(gl) {
  let v = _maxTexSizeCache.get(gl);
  if (v !== undefined) return v;
  const s = gl.getParameter(gl.MAX_TEXTURE_SIZE);
  v = Number.isFinite(s) && s > 0 ? s : 2048;
  _maxTexSizeCache.set(gl, v);
  return v;
}

/** Optional teardown hook for engine.dispose() when destroying the entire WebGL2 context. */
export function disposeCachedRendererPrograms(gl) {
  if (!gl) return;
  const map = _programCache.get(gl);
  if (map) {
    for (const entry of map.values()) {
      if (entry && entry.prog) gl.deleteProgram(entry.prog);
    }
    map.clear();
    _programCache.delete(gl);
  }
  const tex = _dummyTexCache.get(gl);
  if (tex) {
    gl.deleteTexture(tex);
    _dummyTexCache.delete(gl);
  }
  _maxPointSizeCache.delete(gl);
  _maxTexSizeCache.delete(gl);
}

// ---------------------------------------------------------------------------
// Zero-readback GL draw-state restore (avoids ~10 gl.getParameter/isEnabled
// stalls per render pass while guaranteeing clean canonical scene GL state)
// ---------------------------------------------------------------------------

const _CANONICAL_DRAW_STATE = Object.freeze({ canonical: true });

export function captureDrawState(_gl) {
  return _CANONICAL_DRAW_STATE;
}

export function restoreDrawState(gl, _st) {
  restoreDefaultDrawState(gl);
}

export function nowMs() {
  if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
    return performance.now();
  }
  return Date.now();
}

// ---------------------------------------------------------------------------
// Sensor transforms, style, and shared uniform binders
// ---------------------------------------------------------------------------

export function resolveSensorColorLin(style, sensorId = 0, slotIndex = 0) {
  if (style && Array.isArray(style.colorLin) && style.colorLin.length === 3) {
    return style.colorLin;
  }
  const s = (style && Array.isArray(style.linear) && style.linear.length === 3)
    ? style
    : getSensorStyle(slotIndex ?? sensorId);
  const bal = Number.isFinite(s.lumBalance) ? s.lumBalance : 1.0;
  return [s.linear[0] * bal, s.linear[1] * bal, s.linear[2] * bal];
}

export function resolveSensorColorSrgbBytes(style, sensorId = 0, slotIndex = 0) {
  const s = (style && Array.isArray(style.srgb) && style.srgb.length === 3)
    ? style
    : getSensorStyle(slotIndex ?? sensorId);
  return [
    clamp(Math.round(s.srgb[0] * 255), 0, 255),
    clamp(Math.round(s.srgb[1] * 255), 0, 255),
    clamp(Math.round(s.srgb[2] * 255), 0, 255),
  ];
}

export function computeSensorTransforms(calib, captureMat = null) {
  const rig = calib ? calib.rig || null : null;
  const ext = calib ? calib.extrinsic || null : null;
  const d2w = composeDepthToWorld(rig, captureMat || null);
  const g2w = ext ? composeGridToWorld(ext, rig, captureMat || null) : d2w;
  return {
    d2w,
    g2w,
    rG2w: m3FromM4(g2w),
    tG2w: [g2w[12], g2w[13], g2w[14]],
    sensorOrigin: [d2w[12], d2w[13], d2w[14]],
    // Depth-optical +Z is forward; column 2 of d2w maps it to world forward.
    sensorFwd: v3Norm([d2w[8], d2w[9], d2w[10]], [0, 0, -1]),
  };
}

/** Compose grid-optical -> depth-optical (CEXT) -> color-optical (M_d2c * M_g2d). */
export function computeGridToColor(calib) {
  if (!calib || !calib.color) return null;
  const c = calib.color;
  const mD2c = m4FromRtRowMajor(c.R, c.t || [0, 0, 0]);
  const mG2c = calib.extrinsic
    ? m4Mul(mD2c, m4FromRtRowMajor(calib.extrinsic.R, calib.extrinsic.t || [0, 0, 0]))
    : mD2c;
  return {
    R: m3FromM4(mG2c),
    t: [mG2c[12], mG2c[13], mG2c[14]],
  };
}

const _invViewRotScratch = new Float32Array(9);
/** Transpose upper-left 3x3 of an orthonormal column-major view mat4 (view -> world). */
export function computeInvViewRot(view, out = _invViewRotScratch) {
  if (!view) {
    out[0] = 1; out[1] = 0; out[2] = 0;
    out[3] = 0; out[4] = 1; out[5] = 0;
    out[6] = 0; out[7] = 0; out[8] = 1;
    return out;
  }
  out[0] = view[0]; out[1] = view[4]; out[2] = view[8];
  out[3] = view[1]; out[4] = view[5]; out[5] = view[9];
  out[6] = view[2]; out[7] = view[6]; out[8] = view[10];
  return out;
}

export function computeModeScale(frame) {
  if (!frame) return 1.0;
  const w = frame.kind === 'depth'
    ? (frame.gridW || 0)
    : (frame.grid ? frame.grid.width || 0 : 0);
  if (w <= 0) return 1.0;
  if (frame.isDemo) return w <= 360 ? 1.65 : 1.0;
  if (w <= 200) return 2.2;
  if (w <= 360) return 1.65;
  return 1.0;
}

export function computeWavePhase(opts, slotIndex = 0, sensorCount = 3) {
  if (opts && Array.isArray(opts.wavePhases) && Number.isFinite(opts.wavePhases[slotIndex])) {
    return opts.wavePhases[slotIndex];
  }
  const base = opts && Number.isFinite(opts.wavePhase) ? opts.wavePhase : 0.0;
  const denom = Math.max(sensorCount || 3, 3);
  const raw = base - (slotIndex || 0) / denom;
  return ((raw % 1) + 1) % 1;
}

export function getDepthRampRange(opts, isDemo = false) {
  const minM = opts && Number.isFinite(opts.depthMinM) ? opts.depthMinM : (isDemo ? 1.55 : 0.8);
  const maxM = opts && Number.isFinite(opts.depthMaxM) ? opts.depthMaxM : (isDemo ? 2.75 : 3.5);
  return [minM, maxM > minM + 1e-3 ? maxM : minM + 1e-3];
}

export function getDepthClampMm(isDemo) {
  return isDemo ? [500, 5460] : [1, 65535];
}

export function bindUnprojectUniforms(gl, u, {
  isXyz = false,
  isDemo = false,
  stepU = 1,
  stepV = 1,
  calib = null,
  xyTex = null,
  transforms,
  slotIndex = 0,
  opts = DEFAULT_RENDER_OPTIONS,
  captureMat = IDENTITY_M4,
  shellSepOverride = null,
  noiseScaleOverride = null,
  assembleOverride = null,
  texUnit = 0,
}) {
  if (u.uXyTable != null) {
    gl.activeTexture(gl.TEXTURE0 + texUnit);
    gl.bindTexture(gl.TEXTURE_2D, (!isXyz && xyTex && xyTex.tex) ? xyTex.tex : getDummyTexture(gl));
    gl.uniform1i(u.uXyTable, texUnit);
  }
  if (u.uTexSize != null) {
    if (!isXyz && xyTex) gl.uniform2i(u.uTexSize, xyTex.width | 0, xyTex.height | 0);
    else gl.uniform2i(u.uTexSize, 1, 1);
  }
  if (u.uGridStep != null) {
    gl.uniform2f(u.uGridStep, Math.max(1, stepU || 1), Math.max(1, stepV || 1));
  }
  const d = calib && calib.depth ? calib.depth : null;
  if (u.uPrincipal != null) {
    gl.uniform2f(u.uPrincipal, d ? d.cx : 0.0, d ? d.cy : 0.0);
  }
  if (u.uFocal != null) {
    gl.uniform2f(u.uFocal, d ? d.fx : 1.0, d ? d.fy : 1.0);
  }
  if (u.uPinhole != null) {
    gl.uniform1f(u.uPinhole, opts.unprojection === 'pinhole' ? 1.0 : 0.0);
  }
  if (u.uNoiseScale != null) {
    const ns = noiseScaleOverride !== null ? noiseScaleOverride : (opts.noiseScale ?? 1.0);
    gl.uniform1f(u.uNoiseScale, ns);
  }
  if (u.uDepthRangeMm != null) {
    if (isDemo) gl.uniform2f(u.uDepthRangeMm, 500.0, 5460.0);
    else gl.uniform2f(u.uDepthRangeMm, 1.0, 65535.0);
  }
  if (u.uShellSep != null) {
    const sep = shellSepOverride !== null ? shellSepOverride : (opts.shellSeparation ?? 0.0);
    gl.uniform1f(u.uShellSep, sep);
  }
  if (u.uR_d2w != null) gl.uniformMatrix3fv(u.uR_d2w, false, transforms.rG2w);
  if (u.uT_d2w != null) {
    gl.uniform3f(u.uT_d2w, transforms.tG2w[0], transforms.tG2w[1], transforms.tG2w[2]);
  }
  if (u.uSensorOrigin != null) {
    gl.uniform3f(
      u.uSensorOrigin,
      transforms.sensorOrigin[0],
      transforms.sensorOrigin[1],
      transforms.sensorOrigin[2]
    );
  }
  if (u.uCamIndex != null) gl.uniform1f(u.uCamIndex, slotIndex || 0);
  if (u.uAssemble != null) {
    const asm = assembleOverride !== null ? assembleOverride : (opts.assemble ?? 1.0);
    gl.uniform1f(u.uAssemble, asm);
  }
  if (u.uPreUnprojected != null) gl.uniform1f(u.uPreUnprojected, isXyz ? 1.0 : 0.0);
  if (u.uCaptureMat != null) gl.uniformMatrix4fv(u.uCaptureMat, false, captureMat || IDENTITY_M4);
}

const _IDENTITY_M3 = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);

/** Bind COLOR_UV_GLSL uniforms; `crop` is (u0, v0, u1, v1) normalized full-image rect. */
export function bindColorUvUniforms(gl, u, calib, crop = null, g2c = null) {
  const c = calib && calib.color ? calib.color : null;
  if (!c) {
    if (u.uHasColorCalib != null) gl.uniform1f(u.uHasColorCalib, 0.0);
    if (u.uR_g2c != null) gl.uniformMatrix3fv(u.uR_g2c, false, _IDENTITY_M3);
    if (u.uT_g2c != null) gl.uniform3f(u.uT_g2c, 0, 0, 0);
    if (u.uColorIntr != null) gl.uniform4f(u.uColorIntr, 1, 1, 0, 0);
    if (u.uColorSize != null) gl.uniform2f(u.uColorSize, 1, 1);
    if (u.uColorDist0 != null) gl.uniform4f(u.uColorDist0, 0, 0, 0, 0);
    if (u.uColorDist1 != null) gl.uniform4f(u.uColorDist1, 0, 0, 0, 0);
    if (u.uColorCrop != null) gl.uniform4f(u.uColorCrop, 0, 0, 1, 1);
    return;
  }
  const xf = g2c || computeGridToColor(calib);
  const dist = c.dist || [];
  if (u.uHasColorCalib != null) gl.uniform1f(u.uHasColorCalib, 1.0);
  if (u.uR_g2c != null) gl.uniformMatrix3fv(u.uR_g2c, false, xf.R);
  if (u.uT_g2c != null) gl.uniform3f(u.uT_g2c, xf.t[0], xf.t[1], xf.t[2]);
  if (u.uColorIntr != null) gl.uniform4f(u.uColorIntr, c.fx, c.fy, c.cx, c.cy);
  if (u.uColorSize != null) gl.uniform2f(u.uColorSize, c.w || 1, c.h || 1);
  if (u.uColorDist0 != null) {
    gl.uniform4f(u.uColorDist0, dist[0] || 0, dist[1] || 0, dist[2] || 0, dist[3] || 0);
  }
  if (u.uColorDist1 != null) {
    gl.uniform4f(u.uColorDist1, dist[4] || 0, dist[5] || 0, dist[6] || 0, dist[7] || 0);
  }
  if (u.uColorCrop != null) {
    const cr = crop && crop.length >= 4 ? crop : [0, 0, 1, 1];
    gl.uniform4f(u.uColorCrop, cr[0], cr[1], cr[2], cr[3]);
  }
}

export function sameRigidPose(a, b) {
  if (a === b) return true;
  if (!a || !b) return !a && !b;
  const ta = a.t, tb = b.t;
  if (!ta || !tb || ta[0] !== tb[0] || ta[1] !== tb[1] || ta[2] !== tb[2]) return false;
  const ra = a.R, rb = b.R;
  if (!ra || !rb) return !ra && !rb;
  const aNested = Array.isArray(ra[0]);
  const bNested = Array.isArray(rb[0]);
  for (let i = 0; i < 9; i++) {
    const va = aNested ? ra[(i / 3) | 0][i % 3] : ra[i];
    const vb = bNested ? rb[(i / 3) | 0][i % 3] : rb[i];
    if (va !== vb) return false;
  }
  return true;
}

export function cloneRigidPose(pose) {
  if (!pose || !pose.R) return null;
  const r = pose.R;
  const flat = Array.isArray(r[0])
    ? [r[0][0], r[0][1], r[0][2], r[1][0], r[1][1], r[1][2], r[2][0], r[2][1], r[2][2]]
    : [r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8]];
  const t = pose.t || [0, 0, 0];
  return { R: flat, t: [t[0], t[1], t[2]] };
}

// ---------------------------------------------------------------------------
// Grid & CPU unprojection helpers (pure JS, zero protocol imports)
// ---------------------------------------------------------------------------

export function hasFrameGrid(frame) {
  if (!frame) return false;
  if (frame.kind === 'depth') {
    return (frame.gridW | 0) > 0 && (frame.gridH | 0) > 0 &&
      (frame.count === 0 || Boolean(frame.indices || (frame.u && frame.v)));
  }
  if (frame.kind === 'xyz') {
    const g = frame.grid;
    return Boolean(
      g && (g.width | 0) > 0 && (g.height | 0) > 0 &&
      (frame.count === 0 || (g.indices && g.indices.length >= frame.count))
    );
  }
  return false;
}

/** Return `{ width, height, indices }` for either a depth or xyz frame, reusing `scratch.indices`. */
export function resolveFrameGrid(frame, scratch = null) {
  if (!frame) return null;
  const count = frame.count | 0;
  if (frame.kind === 'depth') {
    const width = frame.gridW | 0;
    const height = frame.gridH | 0;
    if (width <= 0 || height <= 0) return null;
    if (frame.indices && frame.indices.length >= count) {
      return { width, height, indices: frame.indices };
    }
    if (count === 0) return { width, height, indices: new Uint32Array(0) };
    if (!frame.u || !frame.v || frame.u.length < count || frame.v.length < count) return null;
    let idx = scratch && scratch.indices;
    if (!idx || idx.length < count) {
      idx = new Uint32Array(count);
      if (scratch) scratch.indices = idx;
    }
    const u = frame.u;
    const v = frame.v;
    for (let i = 0; i < count; i++) {
      idx[i] = v[i] * width + u[i];
    }
    return { width, height, indices: idx };
  }
  if (frame.kind === 'xyz') {
    const g = frame.grid;
    if (!g || (g.width | 0) <= 0 || (g.height | 0) <= 0) return null;
    if (count > 0 && (!g.indices || g.indices.length < count)) return null;
    return { width: g.width | 0, height: g.height | 0, indices: g.indices || new Uint32Array(0) };
  }
  return null;
}

/** Return a reusable Int32Array of length >= size initialized to -1. */
export function ensureCellMap(scratch, size) {
  if (scratch && scratch.cellMap && scratch.cellMap.length >= size) {
    return scratch.cellMap;
  }
  const map = new Int32Array(Math.max(size, 1));
  map.fill(-1);
  if (scratch) scratch.cellMap = map;
  return map;
}

/**
 * Unproject a NormalizedFrame ('depth' or 'xyz') into capture-world `p_cap`
 * (or scene-world `p_world` when `opts.captureMat` is supplied).
 *
 * Invalid/zero-depth pixels (and flying pixels when `skipFlying` is true) are
 * compacted out; `rgb`, `grid.indices`, `depthM`, and `ir16` stay aligned.
 */
export function unprojectFrameToCap(frame, calib = null, opts = {}) {
  const {
    skipFlying = false,
    noiseScale = 0,
    pinhole = false,
    includeGrid = false,
    includeDepthM = false,
    includeIr16 = false,
    copy = false,
    rigOverride = undefined,
    captureMat = null,
    shellSeparation = 0,
    scratch = null,
  } = opts;

  if (!frame || !(frame.count > 0)) {
    return {
      positions: new Float32Array(0),
      rgb: null,
      count: 0,
      grid: null,
      uv: null,
      depthM: null,
      ir16: null,
    };
  }

  const count = frame.count | 0;

  if (frame.kind === 'xyz') {
    const srcPos = frame.positions;
    if (!srcPos || srcPos.length < count * 3) {
      return {
        positions: new Float32Array(0),
        rgb: null,
        count: 0,
        grid: null,
        uv: null,
        depthM: null,
        ir16: null,
      };
    }
    const rig = rigOverride !== undefined ? rigOverride : (calib ? calib.rig || null : null);
    const needPull = shellSeparation > 0.0001;
    let pullX = 0, pullY = 0, pullZ = 0;
    let ox = 0, oy = 0, oz = 0;
    if (needPull || includeDepthM) {
      const d2w = composeDepthToWorld(rig, captureMat || null);
      ox = d2w[12]; oy = d2w[13]; oz = d2w[14];
      if (needPull) {
        const pd = v3Norm([ox, 0, oz], [0, 0, 1]);
        pullX = pd[0] * shellSeparation;
        pullY = pd[1] * shellSeparation;
        pullZ = pd[2] * shellSeparation;
      }
    }

    let positions;
    if (!captureMat && !needPull && !copy) {
      positions = srcPos.length === count * 3 ? srcPos : srcPos.subarray(0, count * 3);
    } else {
      let buf = (!copy && scratch && scratch.positions && scratch.positions.length >= count * 3)
        ? scratch.positions
        : new Float32Array(count * 3);
      if (!copy && scratch) scratch.positions = buf;
      if (captureMat) {
        const m = captureMat;
        const m0 = m[0], m1 = m[1], m2 = m[2];
        const m4 = m[4], m5 = m[5], m6 = m[6];
        const m8 = m[8], m9 = m[9], m10 = m[10];
        const m12 = m[12] + pullX, m13 = m[13] + pullY, m14 = m[14] + pullZ;
        for (let i = 0; i < count; i++) {
          const i3 = i * 3;
          const x = srcPos[i3], y = srcPos[i3 + 1], z = srcPos[i3 + 2];
          buf[i3] = m0 * x + m4 * y + m8 * z + m12;
          buf[i3 + 1] = m1 * x + m5 * y + m9 * z + m13;
          buf[i3 + 2] = m2 * x + m6 * y + m10 * z + m14;
        }
      } else if (needPull) {
        for (let i = 0; i < count; i++) {
          const i3 = i * 3;
          buf[i3] = srcPos[i3] + pullX;
          buf[i3 + 1] = srcPos[i3 + 1] + pullY;
          buf[i3 + 2] = srcPos[i3 + 2] + pullZ;
        }
      } else {
        buf.set(srcPos.subarray(0, count * 3));
      }
      positions = buf.subarray(0, count * 3);
    }

    let rgb = null;
    if (frame.rgb && frame.rgb.length >= count * 3) {
      rgb = copy ? frame.rgb.slice(0, count * 3) : frame.rgb.subarray(0, count * 3);
    }
    let grid = null;
    if (includeGrid && frame.grid && frame.grid.indices && frame.grid.indices.length >= count) {
      grid = {
        width: frame.grid.width | 0,
        height: frame.grid.height | 0,
        indices: copy ? frame.grid.indices.slice(0, count) : frame.grid.indices.subarray(0, count),
      };
    }
    let depthM = null;
    if (includeDepthM) {
      let db = (!copy && scratch && scratch.depthM && scratch.depthM.length >= count)
        ? scratch.depthM
        : new Float32Array(count);
      if (!copy && scratch) scratch.depthM = db;
      for (let i = 0; i < count; i++) {
        const i3 = i * 3;
        const dx = positions[i3] - ox;
        const dy = positions[i3 + 1] - oy;
        const dz = positions[i3 + 2] - oz;
        db[i] = Math.sqrt(dx * dx + dy * dy + dz * dz);
      }
      depthM = db.subarray(0, count);
    }
    const uv = frame.uv && frame.uv.length >= count * 2
      ? (copy ? frame.uv.slice(0, count * 2) : frame.uv.subarray(0, count * 2))
      : null;
    return { positions, rgb, count, grid, uv, depthM, ir16: null };
  }

  // kind === 'depth'
  const xyTable = calib && calib.xyTable ? calib.xyTable : null;
  const depthCal = calib && calib.depth ? calib.depth : null;
  if (!xyTable && !(pinhole && depthCal)) {
    return {
      positions: new Float32Array(0),
      rgb: null,
      count: 0,
      grid: null,
      uv: null,
      depthM: null,
      ir16: null,
    };
  }

  const uArr = frame.u;
  const vArr = frame.v;
  const dArr = frame.depthMm;
  if (!uArr || !vArr || !dArr) {
    return {
      positions: new Float32Array(0),
      rgb: null,
      count: 0,
      grid: null,
      uv: null,
      depthM: null,
      ir16: null,
    };
  }

  const rig = rigOverride !== undefined ? rigOverride : (calib ? calib.rig || null : null);
  const ext = calib ? calib.extrinsic || null : null;
  const g2w = composeGridToWorld(ext, rig, captureMat || null);
  const m0 = g2w[0], m1 = g2w[1], m2 = g2w[2];
  const m4 = g2w[4], m5 = g2w[5], m6 = g2w[6];
  const m8 = g2w[8], m9 = g2w[9], m10 = g2w[10];
  let m12 = g2w[12], m13 = g2w[13], m14 = g2w[14];

  if (shellSeparation > 0.0001) {
    const d2w = ext ? composeDepthToWorld(rig, captureMat || null) : g2w;
    const pd = v3Norm([d2w[12], 0, d2w[14]], [0, 0, 1]);
    m12 += pd[0] * shellSeparation;
    m13 += pd[1] * shellSeparation;
    m14 += pd[2] * shellSeparation;
  }

  const stepU = Math.max(1, frame.stepU || 1);
  const stepV = Math.max(1, frame.stepV || 1);
  const gridW = frame.gridW | 0;
  const gridH = frame.gridH | 0;
  const xy = xyTable ? xyTable.xy : null;
  const xyW = xyTable ? xyTable.width : 0;
  const xyH = xyTable ? xyTable.height : 0;
  const usePinhole = Boolean(pinhole && depthCal);
  const fx = depthCal ? Math.max(depthCal.fx, 1.0) : 1.0;
  const fy = depthCal ? Math.max(depthCal.fy, 1.0) : 1.0;
  const cx = depthCal ? depthCal.cx : 0.0;
  const cy = depthCal ? depthCal.cy : 0.0;

  const flags = skipFlying ? frame.flags : null;
  const noiseArr = (noiseScale !== 0 && frame.noiseDeltaMm) ? frame.noiseDeltaMm : null;
  const [minMm, maxMm] = getDepthClampMm(Boolean(frame.isDemo));
  const srcRgb = (frame.rgb && frame.rgb.length >= count * 3) ? frame.rgb : null;
  const srcIr = (includeIr16 && frame.ir16 && frame.ir16.length >= count) ? frame.ir16 : null;
  const wantGrid = includeGrid && gridW > 0 && gridH > 0;

  const posBuf = (!copy && scratch && scratch.positions && scratch.positions.length >= count * 3)
    ? scratch.positions
    : new Float32Array(count * 3);
  if (!copy && scratch) scratch.positions = posBuf;

  let rgbBuf = null;
  if (srcRgb) {
    rgbBuf = (!copy && scratch && scratch.rgb && scratch.rgb.length >= count * 3)
      ? scratch.rgb
      : new Uint8Array(count * 3);
    if (!copy && scratch) scratch.rgb = rgbBuf;
  }

  let idxBuf = null;
  if (wantGrid) {
    idxBuf = (!copy && scratch && scratch.outIndices && scratch.outIndices.length >= count)
      ? scratch.outIndices
      : new Uint32Array(count);
    if (!copy && scratch) scratch.outIndices = idxBuf;
  }

  let depthBuf = null;
  if (includeDepthM) {
    depthBuf = (!copy && scratch && scratch.depthM && scratch.depthM.length >= count)
      ? scratch.depthM
      : new Float32Array(count);
    if (!copy && scratch) scratch.depthM = depthBuf;
  }

  let irBuf = null;
  if (srcIr) {
    irBuf = (!copy && scratch && scratch.ir16 && scratch.ir16.length >= count)
      ? scratch.ir16
      : new Uint16Array(count);
    if (!copy && scratch) scratch.ir16 = irBuf;
  }

  let out = 0;
  for (let i = 0; i < count; i++) {
    if (flags && (flags[i] & 1)) continue;
    let zMm = dArr[i];
    if (!(zMm > 0.5)) continue;
    const ui = uArr[i];
    const vi = vArr[i];
    const fu = ui * stepU;
    const fv = vi * stepV;

    let rx, ry;
    if (xy) {
      let ix = (fu + 0.5) | 0;
      let iy = (fv + 0.5) | 0;
      if (ix < 0) ix = 0; else if (ix >= xyW) ix = xyW - 1;
      if (iy < 0) iy = 0; else if (iy >= xyH) iy = xyH - 1;
      const o4 = (iy * xyW + ix) * 4;
      if (xy[o4 + 2] < 0.5) continue;
      if (usePinhole) {
        rx = (fu - cx) / fx;
        ry = (fv - cy) / fy;
      } else {
        rx = xy[o4];
        ry = xy[o4 + 1];
      }
    } else {
      rx = (fu - cx) / fx;
      ry = (fv - cy) / fy;
    }

    if (noiseArr) zMm += noiseArr[i] * noiseScale;
    if (zMm < minMm) zMm = minMm;
    else if (zMm > maxMm) zMm = maxMm;

    const z = zMm * 0.001;
    const px = rx * z;
    const py = ry * z;

    const o3 = out * 3;
    posBuf[o3] = m0 * px + m4 * py + m8 * z + m12;
    posBuf[o3 + 1] = m1 * px + m5 * py + m9 * z + m13;
    posBuf[o3 + 2] = m2 * px + m6 * py + m10 * z + m14;

    if (rgbBuf) {
      const i3 = i * 3;
      rgbBuf[o3] = srcRgb[i3];
      rgbBuf[o3 + 1] = srcRgb[i3 + 1];
      rgbBuf[o3 + 2] = srcRgb[i3 + 2];
    }
    if (idxBuf) idxBuf[out] = vi * gridW + ui;
    if (depthBuf) depthBuf[out] = z;
    if (irBuf) irBuf[out] = srcIr[i];
    out++;
  }

  return {
    positions: copy && out < count ? posBuf.slice(0, out * 3) : posBuf.subarray(0, out * 3),
    rgb: rgbBuf ? (copy && out < count ? rgbBuf.slice(0, out * 3) : rgbBuf.subarray(0, out * 3)) : null,
    count: out,
    grid: idxBuf
      ? {
          width: gridW,
          height: gridH,
          indices: copy && out < count ? idxBuf.slice(0, out) : idxBuf.subarray(0, out),
        }
      : null,
    uv: null,
    depthM: depthBuf ? (copy && out < count ? depthBuf.slice(0, out) : depthBuf.subarray(0, out)) : null,
    ir16: irBuf ? (copy && out < count ? irBuf.slice(0, out) : irBuf.subarray(0, out)) : null,
  };
}
