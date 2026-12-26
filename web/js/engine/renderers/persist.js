// Pure WebGL2 HDR per-grid-cell temporal-accumulator ("persist") renderer.
// - GPU-scatters incoming valid points as 1-px gl.POINTS into gridW x gridH
//   homePos (RGBA32F/RGBA16F: xyz_cap, observed) and homeCol (RGBA8: sRGB, irEnc)
//   via two portable single-attachment offscreen passes (no full-grid CPU upload,
//   true GPU unprojection for CPV3/K4AS, plus kind:'xyz' support).
// - Stores xyz in p_cap space and applies ctx.captureMat at render time so
//   floor-snap moves the cloud immediately without temporal smearing.
// - Steps posConf and col ping-pong float FBOs once per render frame via
//   withOffscreenPass (XR-safe FBO/viewport restore).
// - Renders gridW * gridH gl.POINTS via gl_VertexID (no huge VBO), culling
//   conf < persistMinConf offscreen, in 'normal', 'additive', or 'multiply' blend.

import {
  createDataTexture,
  createDynamicBuffer,
  createFullscreenVao,
  createPingPongFbo,
  deleteDynamicBuffer,
  detectFloatRenderFormat,
  uploadDynamicBuffer,
  withOffscreenPass,
} from '../gl_utils.js';
import { clamp } from '../math3d.js';
import {
  COLOR_MODE_GLSL,
  COLOR_MODE_MAP,
  COMMON_MATH,
  DIRECT_OUT_GLSL,
  FULLSCREEN_VS,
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
  computeInvViewRot,
  computeModeScale,
  computeSensorTransforms,
  getCachedProgram,
  getDepthRampRange,
  getMaxPointSize,
  getMaxTextureSize,
  resolveSensorColorLin,
  restoreDrawState,
} from './frame_geom.js';

export const MAX_PERSIST_CELLS = 2048 * 2048;

export const PERSIST_SCATTER_VS = `${HEADER}
${COMMON_MATH}
${UNPROJECT_UNIFORMS}

layout(location = 0) in vec3 aUOrPos;       // depth: (u, 0, 0) uint16; xyz: p_cap float32x3
layout(location = 1) in float aV;           // depth: v uint16
layout(location = 2) in float aCleanMm;     // depth: depthMm uint16
layout(location = 3) in float aNoiseDeltaMm;// depth K4AS: int16 (disabled -> 0)
layout(location = 4) in vec3 aRgb;          // sRGB uint8 normalized (disabled -> 1,1,1)
layout(location = 5) in float aFlags;       // depth K4AS: uint8 (disabled -> 0)
layout(location = 6) in float aIr16;        // depth K4AS: uint16 (disabled -> 0)
layout(location = 7) in float aGridIdx;     // xyz: linear grid index (uint32 -> float)

uniform float uPreUnprojected;
uniform ivec2 uGridSize;
uniform int uScatterTarget; // 0 = homePos (xyz_cap, 1), 1 = homeCol (sRGB, irEnc)
uniform float uFlyingPixels;
uniform float uHasIr16;

out vec4 vOut;

void main() {
  gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
  gl_PointSize = 0.0;
  vOut = vec4(0.0);

  int flags = int(aFlags + 0.5);
  if ((flags & 1) != 0 && uFlyingPixels < 0.5) return;

  int gu;
  int gv;
  vec3 pCap;

  if (uPreUnprojected > 0.5) {
    int gi = int(aGridIdx + 0.5);
    if (gi < 0 || gi >= uGridSize.x * uGridSize.y) return;
    gu = gi % uGridSize.x;
    gv = gi / uGridSize.x;
    pCap = aUOrPos;
    if (isnan(pCap.x) || isnan(pCap.y) || isnan(pCap.z) ||
        isinf(pCap.x) || isinf(pCap.y) || isinf(pCap.z)) {
      return;
    }
  } else {
    gu = int(aUOrPos.x + 0.5);
    gv = int(aV + 0.5);
    if (gu < 0 || gu >= uGridSize.x || gv < 0 || gv >= uGridSize.y) return;
    float zMeters;
    // Caller binds uR_d2w/uT_d2w with captureMat=null and uShellSep=0 so pCap stays in p_cap.
    if (!unprojectPoint(aUOrPos.x, aV, aCleanMm, aNoiseDeltaMm, pCap, zMeters)) {
      return;
    }
  }

  vec2 ndc = (vec2(float(gu) + 0.5, float(gv) + 0.5) / vec2(uGridSize)) * 2.0 - 1.0;
  gl_Position = vec4(ndc, 0.0, 1.0);
  gl_PointSize = 1.0;

  if (uScatterTarget == 0) {
    vOut = vec4(pCap, 1.0);
  } else {
    float irEnc = (uHasIr16 > 0.5)
      ? clamp(sqrt(max(aIr16, 0.0) / 16384.0), 0.0, 1.0)
      : 1.0;
    vOut = vec4(clamp(aRgb, vec3(0.0), vec3(1.0)), irEnc);
  }
}
`;

export const PERSIST_SCATTER_FS = `${HEADER}
in vec4 vOut;
out vec4 fragColor;
void main() {
  fragColor = vOut;
}
`;

export const PERSIST_POS_FS = `${HEADER}
uniform sampler2D uPrevPos;
uniform sampler2D uHomePos;
uniform ivec2 uGridSize;
uniform float uDt;
uniform float uEase;
uniform float uSnap;
uniform float uAcquire;
uniform float uFade;

in vec2 vUv;
out vec4 fragColor;

void main() {
  ivec2 tc = clamp(ivec2(gl_FragCoord.xy), ivec2(0), max(uGridSize - ivec2(1), ivec2(0)));
  vec4 cur = texelFetch(uPrevPos, tc, 0);
  vec4 home = texelFetch(uHomePos, tc, 0);
  vec3 pos = cur.xyz;
  float conf = (isnan(cur.w) || isinf(cur.w)) ? 0.0 : clamp(cur.w, 0.0, 1.0);

  if (home.w > 0.5) {
    float d = distance(pos, home.xyz);
    if (conf < 0.001 || d > uSnap || isnan(d) || isinf(d)) {
      pos = home.xyz;
    } else {
      // Smooth ToF jitter deadband (2.5..9 mm) damps static sensor speckle and
      // multi-shell Z-fighting while keeping real motion 100% responsive.
      float moveGate = smoothstep(0.0025, 0.009, d);
      float k = (1.0 - exp(-max(uEase, 0.0) * uDt)) * mix(0.12, 1.0, moveGate);
      pos = mix(pos, home.xyz, k);
    }
    conf = min(1.0, conf + max(uAcquire, 0.0) * uDt);
  } else {
    conf = max(0.0, conf - max(uFade, 0.0) * uDt);
  }
  fragColor = vec4(pos, conf);
}
`;

export const PERSIST_COL_FS = `${HEADER}
uniform sampler2D uPrevCol;
uniform sampler2D uHomeCol;
uniform sampler2D uHomePos;
uniform sampler2D uPrevPos;
uniform ivec2 uGridSize;
uniform float uDt;
uniform float uColorEase;
uniform float uSnap;

in vec2 vUv;
out vec4 fragColor;

void main() {
  ivec2 tc = clamp(ivec2(gl_FragCoord.xy), ivec2(0), max(uGridSize - ivec2(1), ivec2(0)));
  vec4 col = texelFetch(uPrevCol, tc, 0);
  vec4 hc = texelFetch(uHomeCol, tc, 0);
  vec4 home = texelFetch(uHomePos, tc, 0);
  vec4 prevPos = texelFetch(uPrevPos, tc, 0);

  if (home.w > 0.5) {
    float d = distance(prevPos.xyz, home.xyz);
    bool snap = (prevPos.w < 0.001) || (d > uSnap) || isnan(d) || isinf(d);
    float k = snap ? 1.0 : (1.0 - exp(-max(uColorEase, 0.0) * uDt));
    col = mix(col, hc, k);
  }
  fragColor = col;
}
`;

export const PERSIST_RENDER_VS = `${HEADER}
${COMMON_MATH}

uniform sampler2D uPosTex;
uniform sampler2D uColTex;
uniform ivec2 uGridSize;
uniform mat4 uCaptureMat;
uniform mat4 uViewProj;
uniform vec3 uSensorOrigin;
uniform float uShellSep;
uniform float uMinConf;
uniform float uPointSize;
uniform float uModeScale;
uniform float uProjScale;
uniform float uDpr;
uniform float uMaxPointSize;

out vec3 vRgb;
out vec3 vWorldPos;
out vec3 vMeta; // x=conf, y=zMeters, z=ir16

void main() {
  gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
  gl_PointSize = 0.0;
  vRgb = vec3(0.0);
  vWorldPos = vec3(0.0);
  vMeta = vec3(0.0);

  int gw = max(uGridSize.x, 1);
  int gu = gl_VertexID % gw;
  int gv = gl_VertexID / gw;
  if (gv >= uGridSize.y) return;

  vec4 s = texelFetch(uPosTex, ivec2(gu, gv), 0);
  if (isnan(s.w) || s.w < uMinConf) return;

  vec3 pWorld = (uCaptureMat * vec4(s.xyz, 1.0)).xyz;
  if (uShellSep > 0.0001) {
    vec3 pullDir = safeNormalize(vec3(uSensorOrigin.x, 0.0, uSensorOrigin.z), vec3(0.0, 0.0, 1.0));
    pWorld += pullDir * uShellSep;
  }

  vec4 clip = uViewProj * vec4(pWorld, 1.0);
  if (clip.w <= 0.02) return;

  vec4 c = texelFetch(uColTex, ivec2(gu, gv), 0);
  float worldDiam = 0.0085 * uModeScale;
  float basePx = (worldDiam * uProjScale / max(clip.w, 0.22) + 0.80 * uDpr) * max(uPointSize, 0.05);
  float maxPx = min(28.0 * max(1.0, uPointSize) * uDpr, uMaxPointSize);
  gl_PointSize = clamp(basePx, min(1.75 * uDpr, maxPx), maxPx);
  gl_Position = clip;

  vRgb = srgbToLinear(c.rgb);
  vWorldPos = pWorld;
  float ir16 = c.a * c.a * 16384.0;
  vMeta = vec3(clamp(s.w, 0.0, 1.0), length(pWorld - uSensorOrigin), ir16);
}
`;

export const PERSIST_RENDER_FS = `${HEADER}
${COMMON_MATH}
${COLOR_MODE_GLSL}
${LIGHTING_GLSL}
${SURFACE_COLOR_GLSL}
${DIRECT_OUT_GLSL}

uniform vec3 uCamPos;
uniform mat3 uInvViewRot;
uniform vec3 uSensorColor;
uniform int uColorMode;
uniform int uBlendMode; // 0=normal (alpha-tested opaque), 1=additive, 2=multiply
uniform float uHasIr16;
uniform float uTime;
uniform vec2 uDepthRangeM;

in vec3 vRgb;
in vec3 vWorldPos;
in vec3 vMeta;

out vec4 fragColor;

void main() {
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(c, c);
  float conf = clamp(vMeta.x, 0.0, 1.0);

  if (uBlendMode == 0) {
    // Crisp alpha-tested disc shrinking smoothly with confidence avoids
    // dark depth-rejected halos on overlapping sprites.
    float rMax = mix(0.25, 0.88, conf);
    if (r2 > rMax * rMax) discard;
  } else {
    if (r2 > 1.0) discard;
  }

  vec3 V = safeNormalize(uCamPos - vWorldPos, vec3(0.0, 0.0, 1.0));
  vec3 nView = vec3(c.x, -c.y, sqrt(max(0.0, 1.0 - r2)));
  vec3 nWorld = safeNormalize(uInvViewRot * nView, V);
  float ndotl = clamp(dot(nView, normalize(vec3(0.3, 0.5, 0.7))), 0.0, 1.0);

  vec3 col = evalSurfaceColor(
    uColorMode,
    vRgb,
    uSensorColor,
    vWorldPos,
    nWorld,
    V,
    vMeta.y,
    uDepthRangeM,
    vMeta.z,
    uHasIr16,
    uTime,
    ndotl
  );

  if (uBlendMode == 0) {
    fragColor = vec4(encodeSceneColor(col), 1.0);
  } else if (uBlendMode == 1) {
    float a = sanitizeScalar(smoothstep(1.0, 0.0, r2) * conf * 0.35, 1.0);
    fragColor = vec4(encodeAdditiveColor(col * a), a);
  } else {
    // Paired with blendFunc(DST_COLOR, ONE_MINUS_SRC_ALPHA):
    // out = (mc * a) * dst + dst * (1 - a) = dst * mix(1.0, mc, a) (white-identity edge).
    float a = sanitizeScalar(smoothstep(1.0, 0.0, r2) * conf, 1.0);
    vec3 mc = clamp(encodeSceneColor(col), vec3(0.0), vec3(1.0));
    fragColor = vec4(mc * a, a);
  }
}
`;

const KEY_SCATTER = 'crypt_persist_scatter_v1';
const KEY_POS = 'crypt_persist_pos_v1';
const KEY_COL = 'crypt_persist_col_v1';
const KEY_RENDER = 'crypt_persist_render_v1';

function createSingleFbo(gl, width, height, internalFormat, format, type) {
  const prevFbo = gl.getParameter(gl.FRAMEBUFFER_BINDING);
  const tex = createDataTexture(gl, width, height, internalFormat, format, type, null);
  const fbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
  gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo);
  if (!ok) {
    gl.deleteFramebuffer(fbo);
    gl.deleteTexture(tex);
    return null;
  }
  return { tex, fbo };
}

function clearFboZero(gl, fbo, width, height) {
  const prevClear = gl.getParameter(gl.COLOR_CLEAR_VALUE);
  withOffscreenPass(gl, fbo, width, height, () => {
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
  });
  if (prevClear) gl.clearColor(prevClear[0], prevClear[1], prevClear[2], prevClear[3]);
}

export class PersistCloudRenderer {
  constructor(gl) {
    this.gl = gl;
    this.gridW = 0;
    this.gridH = 0;
    this.cellCount = 0;
    this.initialized = false;
    this.fallbackReason = null;
    this.isDemo = false;
    this.modeScale = 1.0;
    this.hasIr16 = false;
    this._homeCount = 0;
    this._estMaxConf = 0;
    this._needsFirstStep = false;
    this._syncKey = null;

    this._homePos = null;
    this._homeCol = null;
    this._posPp = null;
    this._colPp = null;
    this._emptyVao = createFullscreenVao(gl);

    this.bufs = {
      u: createDynamicBuffer(gl),
      v: createDynamicBuffer(gl),
      depthMm: createDynamicBuffer(gl),
      noiseDeltaMm: createDynamicBuffer(gl),
      pos: createDynamicBuffer(gl),
      rgb: createDynamicBuffer(gl),
      flags: createDynamicBuffer(gl),
      ir16: createDynamicBuffer(gl),
      gridIdx: createDynamicBuffer(gl),
    };

    this.vaoDepth = gl.createVertexArray();
    gl.bindVertexArray(this.vaoDepth);
    this._ptr(0, this.bufs.u, 1, gl.UNSIGNED_SHORT, false, true);
    this._ptr(1, this.bufs.v, 1, gl.UNSIGNED_SHORT, false, true);
    this._ptr(2, this.bufs.depthMm, 1, gl.UNSIGNED_SHORT, false, true);
    this._ptr(3, this.bufs.noiseDeltaMm, 1, gl.SHORT, false, false);
    this._ptr(4, this.bufs.rgb, 3, gl.UNSIGNED_BYTE, true, false);
    this._ptr(5, this.bufs.flags, 1, gl.UNSIGNED_BYTE, false, false);
    this._ptr(6, this.bufs.ir16, 1, gl.UNSIGNED_SHORT, false, false);
    gl.disableVertexAttribArray(7);

    this.vaoXyz = gl.createVertexArray();
    gl.bindVertexArray(this.vaoXyz);
    this._ptr(0, this.bufs.pos, 3, gl.FLOAT, false, true);
    gl.disableVertexAttribArray(1);
    gl.disableVertexAttribArray(2);
    gl.disableVertexAttribArray(3);
    this._ptr(4, this.bufs.rgb, 3, gl.UNSIGNED_BYTE, true, false);
    gl.disableVertexAttribArray(5);
    gl.disableVertexAttribArray(6);
    this._ptr(7, this.bufs.gridIdx, 1, gl.UNSIGNED_INT, false, true);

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

  _disposeTargets() {
    const gl = this.gl;
    if (this._homePos) {
      gl.deleteFramebuffer(this._homePos.fbo);
      gl.deleteTexture(this._homePos.tex);
      this._homePos = null;
    }
    if (this._homeCol) {
      gl.deleteFramebuffer(this._homeCol.fbo);
      gl.deleteTexture(this._homeCol.tex);
      this._homeCol = null;
    }
    if (this._posPp) { this._posPp.dispose(); this._posPp = null; }
    if (this._colPp) { this._colPp.dispose(); this._colPp = null; }
    this.initialized = false;
    this.gridW = 0;
    this.gridH = 0;
    this.cellCount = 0;
    this._homeCount = 0;
    this._estMaxConf = 0;
    this._needsFirstStep = false;
  }

  ensureGrid(gridW, gridH) {
    const w = gridW | 0;
    const h = gridH | 0;
    if (w <= 0 || h <= 0) {
      this.fallbackReason = 'Persistent mode requires a depth grid; showing points.';
      return false;
    }
    if (this.initialized && this.gridW === w && this.gridH === h) {
      this.fallbackReason = null;
      return true;
    }
    this._disposeTargets();

    const gl = this.gl;
    const maxTex = getMaxTextureSize(gl);
    if (w * h > MAX_PERSIST_CELLS || w > maxTex || h > maxTex) {
      this.fallbackReason = `Depth grid ${w}x${h} exceeds persistent buffer limit; showing points.`;
      return false;
    }

    const fmt = detectFloatRenderFormat(gl);
    if (!fmt) {
      this.fallbackReason = 'Float render targets are unsupported on this GPU; showing points.';
      return false;
    }

    // Prefer RGBA16F for color ping-pong to halve VRAM while avoiding 8-bit easing stall.
    const halfFmt = { internalFormat: gl.RGBA16F, format: gl.RGBA, type: gl.HALF_FLOAT, isHalf: true };
    const homePos = createSingleFbo(gl, w, h, fmt.internalFormat, fmt.format, fmt.type);
    const homeCol = homePos ? createSingleFbo(gl, w, h, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE) : null;
    const posPp = homeCol ? createPingPongFbo(gl, w, h, null, fmt) : null;
    let colPp = posPp ? createPingPongFbo(gl, w, h, null, fmt.isHalf ? fmt : halfFmt) : null;
    if (posPp && !colPp && !fmt.isHalf) {
      colPp = createPingPongFbo(gl, w, h, null, fmt);
    }

    if (!homePos || !homeCol || !posPp || !colPp) {
      if (homePos) { gl.deleteFramebuffer(homePos.fbo); gl.deleteTexture(homePos.tex); }
      if (homeCol) { gl.deleteFramebuffer(homeCol.fbo); gl.deleteTexture(homeCol.tex); }
      if (posPp) posPp.dispose();
      if (colPp) colPp.dispose();
      this.fallbackReason = 'Could not allocate float framebuffers for persistent mode; showing points.';
      return false;
    }

    clearFboZero(gl, homePos.fbo, w, h);
    clearFboZero(gl, homeCol.fbo, w, h);
    clearFboZero(gl, posPp.read.fbo, w, h);
    clearFboZero(gl, posPp.write.fbo, w, h);
    clearFboZero(gl, colPp.read.fbo, w, h);
    clearFboZero(gl, colPp.write.fbo, w, h);

    this._homePos = homePos;
    this._homeCol = homeCol;
    this._posPp = posPp;
    this._colPp = colPp;
    this.gridW = w;
    this.gridH = h;
    this.cellCount = w * h;
    this.initialized = true;
    this.fallbackReason = null;
    return true;
  }

  /**
   * GPU-scatter a frame's valid points into `homePos` (p_cap) and `homeCol` (sRGB + irEnc).
   * Returns `true` if handled (including empty frame), `false` if caller should fall back to points.
   */
  uploadFrame(frame, calib = null, xyTex = null, opts = DEFAULT_RENDER_OPTIONS, syncKey = null) {
    if (syncKey !== null && this._syncKey === syncKey) {
      return !this.fallbackReason;
    }

    if (!frame || !(frame.count > 0)) {
      this.clearHome();
      if ((opts.persistFade ?? 2.5) <= 0) this.clear();
      this._syncKey = syncKey;
      this.fallbackReason = null;
      return true;
    }

    const isXyz = frame.kind === 'xyz';
    const gridW = isXyz ? (frame.grid ? frame.grid.width | 0 : 0) : (frame.gridW | 0);
    const gridH = isXyz ? (frame.grid ? frame.grid.height | 0 : 0) : (frame.gridH | 0);
    const n = frame.count | 0;

    if (isXyz && (!frame.grid || !frame.grid.indices || frame.grid.indices.length < n ||
        !frame.positions || frame.positions.length < n * 3)) {
      this.fallbackReason = 'Persistent mode requires a depth grid; showing points.';
      return false;
    }
    if (!isXyz && (!xyTex || !frame.u || !frame.v || !frame.depthMm ||
        frame.u.length < n || frame.v.length < n || frame.depthMm.length < n)) {
      this.fallbackReason = 'Persistent mode is waiting for depth calibration; showing points.';
      return false;
    }

    if (!this.ensureGrid(gridW, gridH)) {
      return false;
    }

    const gl = this.gl;
    this.isDemo = Boolean(frame.isDemo);
    this.modeScale = computeModeScale(frame);
    const hasRgb = Boolean(frame.rgb && frame.rgb.length >= n * 3);
    const hasNoise = !isXyz && Boolean(frame.noiseDeltaMm && frame.noiseDeltaMm.length >= n);
    const hasFlags = !isXyz && Boolean(frame.flags && frame.flags.length >= n);
    const hasIr16 = !isXyz && Boolean(frame.ir16 && frame.ir16.length >= n);
    this.hasIr16 = hasIr16;

    if (isXyz) {
      gl.bindVertexArray(this.vaoXyz);
      uploadDynamicBuffer(gl, this.bufs.pos, frame.positions.subarray(0, n * 3));
      uploadDynamicBuffer(gl, this.bufs.gridIdx, frame.grid.indices.subarray(0, n));
      this._setAttrEnabled(4, hasRgb);
      if (hasRgb) uploadDynamicBuffer(gl, this.bufs.rgb, frame.rgb.subarray(0, n * 3));
    } else {
      gl.bindVertexArray(this.vaoDepth);
      uploadDynamicBuffer(gl, this.bufs.u, frame.u.subarray(0, n));
      uploadDynamicBuffer(gl, this.bufs.v, frame.v.subarray(0, n));
      uploadDynamicBuffer(gl, this.bufs.depthMm, frame.depthMm.subarray(0, n));
      this._setAttrEnabled(3, hasNoise);
      if (hasNoise) uploadDynamicBuffer(gl, this.bufs.noiseDeltaMm, frame.noiseDeltaMm.subarray(0, n));
      this._setAttrEnabled(4, hasRgb);
      if (hasRgb) uploadDynamicBuffer(gl, this.bufs.rgb, frame.rgb.subarray(0, n * 3));
      this._setAttrEnabled(5, hasFlags);
      if (hasFlags) uploadDynamicBuffer(gl, this.bufs.flags, frame.flags.subarray(0, n));
      this._setAttrEnabled(6, hasIr16);
      if (hasIr16) uploadDynamicBuffer(gl, this.bufs.ir16, frame.ir16.subarray(0, n));
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, null);

    // Scatter in p_cap space (captureMat = null, shellSep = 0) so floor-snap never smears.
    const P = getCachedProgram(gl, KEY_SCATTER, PERSIST_SCATTER_VS, PERSIST_SCATTER_FS);
    const u = P.u;
    const capTransforms = computeSensorTransforms(calib, null);
    const prevClear = gl.getParameter(gl.COLOR_CLEAR_VALUE);

    const bindDefaults = () => {
      if (isXyz) {
        gl.vertexAttrib1f(1, 0.0);
        gl.vertexAttrib1f(2, 0.0);
        gl.vertexAttrib1f(3, 0.0);
        if (!hasRgb) gl.vertexAttrib3f(4, 1.0, 1.0, 1.0);
        gl.vertexAttrib1f(5, 0.0);
        gl.vertexAttrib1f(6, 0.0);
      } else {
        if (!hasNoise) gl.vertexAttrib1f(3, 0.0);
        if (!hasRgb) gl.vertexAttrib3f(4, 1.0, 1.0, 1.0);
        if (!hasFlags) gl.vertexAttrib1f(5, 0.0);
        if (!hasIr16) gl.vertexAttrib1f(6, 0.0);
        gl.vertexAttrib1f(7, 0.0);
      }
    };

    try {
      gl.useProgram(P.prog);
      bindUnprojectUniforms(gl, u, {
        isXyz,
        isDemo: this.isDemo,
        stepU: isXyz ? 1 : Math.max(1, frame.stepU || 1),
        stepV: isXyz ? 1 : Math.max(1, frame.stepV || 1),
        calib,
        xyTex,
        transforms: capTransforms,
        slotIndex: 0,
        opts,
        captureMat: IDENTITY_M4,
        shellSepOverride: 0.0,
        assembleOverride: 1.0,
        texUnit: 0,
      });
      if (u.uGridSize != null) gl.uniform2i(u.uGridSize, this.gridW, this.gridH);
      if (u.uFlyingPixels != null) gl.uniform1f(u.uFlyingPixels, opts.flyingPixels === false ? 0.0 : 1.0);
      if (u.uHasIr16 != null) gl.uniform1f(u.uHasIr16, hasIr16 ? 1.0 : 0.0);

      gl.bindVertexArray(isXyz ? this.vaoXyz : this.vaoDepth);
      bindDefaults();

      withOffscreenPass(gl, this._homePos.fbo, this.gridW, this.gridH, () => {
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        if (u.uScatterTarget != null) gl.uniform1i(u.uScatterTarget, 0);
        gl.drawArrays(gl.POINTS, 0, n);
      });

      withOffscreenPass(gl, this._homeCol.fbo, this.gridW, this.gridH, () => {
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        if (u.uScatterTarget != null) gl.uniform1i(u.uScatterTarget, 1);
        gl.drawArrays(gl.POINTS, 0, n);
      });
    } finally {
      gl.bindVertexArray(null);
      if (prevClear) gl.clearColor(prevClear[0], prevClear[1], prevClear[2], prevClear[3]);
    }

    if (this._estMaxConf <= 0) this._needsFirstStep = true;
    this._homeCount = n;
    this._syncKey = syncKey;
    this.fallbackReason = null;
    return true;
  }

  /** Step ping-pong temporal accumulation ONCE per render frame (before stereo eye loop). */
  tick(dt, opts = DEFAULT_RENDER_OPTIONS) {
    if (!this.initialized) return;
    if (this._homeCount <= 0 && this._estMaxConf <= 0) return;

    const acquire = Math.max(0.0, opts.persistAcquire ?? 14.0);
    const fade = Math.max(0.0, opts.persistFade ?? 2.5);
    let effDt = clamp(Number.isFinite(dt) ? dt : 0, 0, 0.1);
    if (effDt <= 0) {
      if (!this._needsFirstStep) return;
      effDt = Math.min(0.25, 1.0 / Math.max(acquire, 1.0));
    }
    this._needsFirstStep = false;

    const gl = this.gl;
    const w = this.gridW;
    const h = this.gridH;
    const snap = Math.max(0.0, opts.persistSnap ?? 0.12);
    const posEase = Math.max(0.0, opts.persistPosEase ?? 12.0);
    const colEase = Math.max(0.0, opts.persistColorEase ?? 10.0);

    const pPos = getCachedProgram(gl, KEY_POS, FULLSCREEN_VS, PERSIST_POS_FS);
    const pCol = getCachedProgram(gl, KEY_COL, FULLSCREEN_VS, PERSIST_COL_FS);

    try {
      gl.bindVertexArray(this._emptyVao);

      // 1. Position + confidence step.
      withOffscreenPass(gl, this._posPp.write.fbo, w, h, () => {
        gl.useProgram(pPos.prog);
        const u = pPos.u;
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this._posPp.read.tex);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, this._homePos.tex);
        if (u.uPrevPos != null) gl.uniform1i(u.uPrevPos, 0);
        if (u.uHomePos != null) gl.uniform1i(u.uHomePos, 1);
        if (u.uGridSize != null) gl.uniform2i(u.uGridSize, w, h);
        if (u.uDt != null) gl.uniform1f(u.uDt, effDt);
        if (u.uEase != null) gl.uniform1f(u.uEase, posEase);
        if (u.uSnap != null) gl.uniform1f(u.uSnap, snap);
        if (u.uAcquire != null) gl.uniform1f(u.uAcquire, acquire);
        if (u.uFade != null) gl.uniform1f(u.uFade, fade);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      });

      // 2. Color + IR step (reads previous posPp.read before swap for snap detection).
      withOffscreenPass(gl, this._colPp.write.fbo, w, h, () => {
        gl.useProgram(pCol.prog);
        const u = pCol.u;
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this._colPp.read.tex);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, this._homeCol.tex);
        gl.activeTexture(gl.TEXTURE2);
        gl.bindTexture(gl.TEXTURE_2D, this._homePos.tex);
        gl.activeTexture(gl.TEXTURE3);
        gl.bindTexture(gl.TEXTURE_2D, this._posPp.read.tex);
        if (u.uPrevCol != null) gl.uniform1i(u.uPrevCol, 0);
        if (u.uHomeCol != null) gl.uniform1i(u.uHomeCol, 1);
        if (u.uHomePos != null) gl.uniform1i(u.uHomePos, 2);
        if (u.uPrevPos != null) gl.uniform1i(u.uPrevPos, 3);
        if (u.uGridSize != null) gl.uniform2i(u.uGridSize, w, h);
        if (u.uDt != null) gl.uniform1f(u.uDt, effDt);
        if (u.uColorEase != null) gl.uniform1f(u.uColorEase, colEase);
        if (u.uSnap != null) gl.uniform1f(u.uSnap, snap);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      });

      this._posPp.swap();
      this._colPp.swap();
    } finally {
      for (let t = 3; t >= 0; t--) {
        gl.activeTexture(gl.TEXTURE0 + t);
        gl.bindTexture(gl.TEXTURE_2D, null);
      }
      gl.bindVertexArray(null);
    }

    if (this._homeCount > 0) {
      this._estMaxConf = Math.min(1.0, this._estMaxConf + acquire * effDt);
    } else {
      this._estMaxConf = Math.max(0.0, this._estMaxConf - fade * effDt);
    }
  }

  hasDrawableCells(minConf = 0.05) {
    return this.initialized && this.cellCount > 0 && this._estMaxConf >= Math.max(minConf, 1e-4);
  }

  needsFirstStep() {
    return this.initialized && this._needsFirstStep && this._homeCount > 0;
  }

  /** Clear observed targets so existing cells fade out smoothly on subsequent ticks. */
  clearHome() {
    this._homeCount = 0;
    this._needsFirstStep = false;
    if (!this.initialized) return;
    clearFboZero(this.gl, this._homePos.fbo, this.gridW, this.gridH);
    clearFboZero(this.gl, this._homeCol.fbo, this.gridW, this.gridH);
  }

  /** Immediately zero all accumulated cells (no fade tail). */
  clear() {
    this._homeCount = 0;
    this._estMaxConf = 0;
    this._needsFirstStep = false;
    this._syncKey = null;
    if (!this.initialized) return;
    const gl = this.gl;
    clearFboZero(gl, this._homePos.fbo, this.gridW, this.gridH);
    clearFboZero(gl, this._homeCol.fbo, this.gridW, this.gridH);
    clearFboZero(gl, this._posPp.read.fbo, this.gridW, this.gridH);
    clearFboZero(gl, this._posPp.write.fbo, this.gridW, this.gridH);
    clearFboZero(gl, this._colPp.read.fbo, this.gridW, this.gridH);
    clearFboZero(gl, this._colPp.write.fbo, this.gridW, this.gridH);
  }

  dispose() {
    const gl = this.gl;
    this._disposeTargets();
    this._syncKey = null;
    if (this._emptyVao) { gl.deleteVertexArray(this._emptyVao); this._emptyVao = null; }
    if (this.vaoDepth) { gl.deleteVertexArray(this.vaoDepth); this.vaoDepth = null; }
    if (this.vaoXyz) { gl.deleteVertexArray(this.vaoXyz); this.vaoXyz = null; }
    for (const k of Object.keys(this.bufs)) {
      deleteDynamicBuffer(gl, this.bufs[k]);
    }
  }
}

/**
 * Draw one batched persistent-cloud pass across `items`.
 * Each item: `{ renderer, sensorId, slotIndex, transforms, style }`.
 */
export function drawPersistPass(gl, items, ctx, opts = DEFAULT_RENDER_OPTIONS) {
  if (!items || items.length === 0) return;
  const minConf = clamp(opts.persistMinConf ?? 0.05, 0.0, 1.0);
  let any = false;
  for (let i = 0; i < items.length; i++) {
    if (items[i].renderer && items[i].renderer.hasDrawableCells(minConf)) {
      any = true;
      break;
    }
  }
  if (!any) return;

  const blend = opts.persistBlend || 'normal';
  const blendIdx = blend === 'additive' ? 1 : (blend === 'multiply' ? 2 : 0);
  const P = getCachedProgram(gl, KEY_RENDER, PERSIST_RENDER_VS, PERSIST_RENDER_FS);
  const u = P.u;
  const saved = captureDrawState(gl);

  try {
    gl.enable(gl.DEPTH_TEST);
    if (blendIdx === 0) {
      gl.depthFunc(gl.LESS);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    } else if (blendIdx === 1) {
      gl.depthFunc(gl.LEQUAL);
      gl.depthMask(false);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
    } else {
      gl.depthFunc(gl.LEQUAL);
      gl.depthMask(false);
      gl.enable(gl.BLEND);
      gl.blendFuncSeparate(gl.DST_COLOR, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE);
    }

    gl.useProgram(P.prog);
    const colorModeIdx = COLOR_MODE_MAP[opts.colorMode] ?? 0;
    const invViewRot = computeInvViewRot(ctx.view);
    const dpr = Math.max(ctx.dpr || 1, 0.5);

    if (u.uPosTex != null) gl.uniform1i(u.uPosTex, 0);
    if (u.uColTex != null) gl.uniform1i(u.uColTex, 1);
    if (u.uCaptureMat != null) gl.uniformMatrix4fv(u.uCaptureMat, false, ctx.captureMat || IDENTITY_M4);
    if (u.uViewProj != null) gl.uniformMatrix4fv(u.uViewProj, false, ctx.viewProj);
    if (u.uCamPos != null) gl.uniform3f(u.uCamPos, ctx.camPos[0], ctx.camPos[1], ctx.camPos[2]);
    if (u.uInvViewRot != null) gl.uniformMatrix3fv(u.uInvViewRot, false, invViewRot);
    if (u.uShellSep != null) gl.uniform1f(u.uShellSep, opts.shellSeparation ?? 0.0);
    if (u.uMinConf != null) gl.uniform1f(u.uMinConf, minConf);
    if (u.uPointSize != null) gl.uniform1f(u.uPointSize, opts.pointSize ?? 1.0);
    if (u.uProjScale != null) gl.uniform1f(u.uProjScale, ctx.projScale);
    if (u.uDpr != null) gl.uniform1f(u.uDpr, dpr);
    if (u.uMaxPointSize != null) gl.uniform1f(u.uMaxPointSize, getMaxPointSize(gl));
    if (u.uColorMode != null) gl.uniform1i(u.uColorMode, colorModeIdx);
    if (u.uBlendMode != null) gl.uniform1i(u.uBlendMode, blendIdx);
    if (u.uTime != null) gl.uniform1f(u.uTime, ctx.time || 0.0);

    bindLightingUniforms(gl, u, ctx.lighting);
    bindDirectOutputUniforms(gl, u, ctx.directOutput, ctx.exposure ?? 1.0);

    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      const r = it.renderer;
      if (!r || !r.hasDrawableCells(minConf)) continue;

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, r._posPp.read.tex);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, r._colPp.read.tex);

      const orig = it.transforms.sensorOrigin;
      const col = resolveSensorColorLin(it.style, it.sensorId, it.slotIndex);
      if (u.uGridSize != null) gl.uniform2i(u.uGridSize, r.gridW, r.gridH);
      if (u.uSensorOrigin != null) gl.uniform3f(u.uSensorOrigin, orig[0], orig[1], orig[2]);
      if (u.uSensorColor != null) gl.uniform3f(u.uSensorColor, col[0], col[1], col[2]);
      if (u.uModeScale != null) gl.uniform1f(u.uModeScale, r.modeScale);
      if (u.uHasIr16 != null) gl.uniform1f(u.uHasIr16, r.hasIr16 ? 1.0 : 0.0);
      if (u.uDepthRangeM != null) {
        const [dMin, dMax] = getDepthRampRange(opts, r.isDemo);
        gl.uniform2f(u.uDepthRangeM, dMin, dMax);
      }

      gl.bindVertexArray(r._emptyVao);
      gl.drawArrays(gl.POINTS, 0, r.cellCount);
    }
  } finally {
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, null);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, null);
    restoreDrawState(gl, saved);
  }
}
