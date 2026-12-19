// 3D Chronophotography Motion Trails (TimeTrailLayer) and Multi-Self Recording
// Echo Blending (MultiEchoManager) for the Crypt WebGL2 HDR engine.
//
// Coordinate system: Y-up meters (matching engine.js, math3d.js, and points.js).
// Zero per-frame GPU allocations, zero synchronous GL readbacks, and clean GL
// state restoration via restoreDefaultDrawState().

import {
  clamp,
  m4Identity,
  v3IsFinite,
  v3Norm,
} from './math3d.js';
import {
  createProgram,
  restoreDefaultDrawState,
} from './gl_utils.js';
import {
  COMMON_MATH,
  DIRECT_OUT_GLSL,
  HEADER,
  bindDirectOutputUniforms,
} from './shader_common.js';
import { ensureFrameXyz } from '../protocol/cpv.js';

export const TIME_TRAIL_MIN_GHOSTS = 2;
export const TIME_TRAIL_MAX_GHOSTS = 12;
export const TIME_TRAIL_MIN_INTERVAL_SEC = 0.1;
export const TIME_TRAIL_MAX_INTERVAL_SEC = 1.5;
export const TIME_TRAIL_DEFAULT_INTERVAL_SEC = 0.35;
export const TIME_TRAIL_DEFAULT_MAX_POINTS = 32768;
export const TIME_TRAIL_STYLES = Object.freeze(['hologram', 'marble', 'ghost']);
export const ECHO_STYLES = Object.freeze(['real', 'hologram', 'marble', 'ghost']);
export const MAX_ECHO_SLOTS = 4;

const STYLE_TO_INDEX = Object.freeze({
  hologram: 0,
  marble: 1,
  ghost: 2,
  real: 3,
});

const IDENTITY_M4 = m4Identity();
const HEAD_JOINT_IDS = [0, 1, 2, 3, 4]; // COCO-17: nose, L/R eye, L/R ear
const MIN_JOINT_CONF = 0.25;

// ---------------------------------------------------------------------------
// Pure exported helpers (Node-testable, zero-allocation)
// ---------------------------------------------------------------------------

/**
 * Compute opacity for a ghost snapshot in a chronophotography trail.
 * `ageIndex = 0` is the newest snapshot; `ageIndex = count - 1` is the oldest.
 * Always returns a finite value in `[0, 1]`.
 */
export function computeGhostAlpha(ageIndex, count, baseOpacity = 1.0) {
  if (!Number.isFinite(ageIndex) || !Number.isFinite(count) || !Number.isFinite(baseOpacity)) {
    return 0;
  }
  const n = Math.floor(count);
  const age = Math.floor(ageIndex);
  if (n <= 0 || age < 0 || age >= n) return 0;
  const base = clamp(baseOpacity, 0, 1);
  if (base <= 0) return 0;
  if (n === 1) return base;
  const t = age / (n - 1);
  const falloff = 0.14 + 0.86 * Math.pow(1.0 - t, 1.5);
  return clamp(base * falloff, 0, 1);
}

/**
 * Transform an echo point cloud in room coordinates (Y-up meters) with optional
 * X-axis mirroring across the YZ plane followed by XZ translation.
 * Writes directly into `dstPos` (safe in-place when `srcPos === dstPos`).
 */
export function transformEchoPoints(
  srcPos,
  dstPos,
  count,
  offsetX = 0,
  offsetZ = 0,
  mirror = false,
) {
  if (!srcPos || !dstPos || !(count > 0)) return dstPos;
  const maxSrc = Math.floor(srcPos.length / 3);
  const maxDst = Math.floor(dstPos.length / 3);
  const n = Math.min(Math.floor(count), maxSrc, maxDst);
  if (n <= 0) return dstPos;

  const signX = mirror ? -1.0 : 1.0;
  const ox = Number.isFinite(offsetX) ? offsetX : 0.0;
  const oz = Number.isFinite(offsetZ) ? offsetZ : 0.0;

  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    dstPos[i3] = srcPos[i3] * signX + ox;
    dstPos[i3 + 1] = srcPos[i3 + 1];
    dstPos[i3 + 2] = srcPos[i3 + 2] + oz;
  }
  return dstPos;
}

// ---------------------------------------------------------------------------
// GLSL ES 3.00 shaders for TimeTrailLayer (HDR + WebXR directOutput)
// ---------------------------------------------------------------------------

export const TIME_TRAIL_VS = `${HEADER}
${COMMON_MATH}

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aRgb;

uniform mat4 uViewProj;
uniform mat4 uCaptureMat;
uniform vec3 uCamPos;
uniform float uProjScale;
uniform float uDpr;
uniform float uMaxPointSize;
uniform float uPointSize;
uniform float uAgeNorm;
uniform int uStyle;

out vec3 vRgb;
out vec3 vWorldPos;
out float vPointSize;
out float vViewDist;

void main() {
  vec3 pWorld = (uCaptureMat * vec4(aPos, 1.0)).xyz;
  vec4 clip = uViewProj * vec4(pWorld, 1.0);
  if (clip.w <= 0.02) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    vRgb = vec3(0.0);
    vWorldPos = pWorld;
    vPointSize = 0.0;
    vViewDist = 1.0;
    return;
  }
  gl_Position = clip;

  float worldDiam = (uStyle == 1) ? 0.0092 : ((uStyle == 2) ? 0.0084 : 0.0072);
  float ageScale = mix(1.0, 0.84, clamp(uAgeNorm, 0.0, 1.0));
  float basePx = (worldDiam * uProjScale / max(clip.w, 0.22) + 0.80 * uDpr) *
                 max(uPointSize, 0.1) * ageScale;
  float maxPx = min(20.0 * max(1.0, uPointSize) * uDpr, max(uMaxPointSize, 1.0));
  float minPx = min(1.8 * uDpr, maxPx);
  float ptSize = clamp(basePx, minPx, maxPx);

  gl_PointSize = ptSize;
  vPointSize = ptSize;
  vRgb = srgbToLinear(aRgb);
  vWorldPos = pWorld;
  vViewDist = max(length(uCamPos - pWorld), 0.12);
}
`;

export const TIME_TRAIL_FS = `${HEADER}
${COMMON_MATH}
${DIRECT_OUT_GLSL}

uniform int uStyle;           // 0=hologram, 1=marble, 2=ghost, 3=real
uniform float uAlpha;
uniform float uAgeNorm;
uniform float uTime;
uniform float uHasFreezeSlice;
uniform float uFreezeSliceY;

in vec3 vRgb;
in vec3 vWorldPos;
in float vPointSize;
in float vViewDist;

out vec4 fragColor;

void main() {
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(c, c);
  if (r2 > 1.0) discard;

  float r = sqrt(max(r2, 0.0));
  vec3 nView = vec3(c.x, -c.y, sqrt(max(0.0, 1.0 - r2)));
  float impDiff = clamp(dot(nView, normalize(vec3(0.36, 0.62, 0.70))), 0.0, 1.0);
  float rim = pow(clamp(1.0 - nView.z, 0.0, 1.0), 2.0);
  float luma = dot(vRgb, vec3(0.2126, 0.7152, 0.0722));
  float age = clamp(uAgeNorm, 0.0, 1.0);

  vec3 col;
  float shapeMask;
  if (uStyle == 0) {
    // Hologram: luminous cyan-to-violet age ramp with vertical chrono scanlines.
    vec3 youngCol = vec3(0.10, 0.76, 1.05);
    vec3 oldCol = vec3(0.46, 0.24, 1.02);
    vec3 tint = mix(youngCol, oldCol, age);
    float scan = 0.86 + 0.14 * sin(vWorldPos.y * 42.0 - uTime * 3.0);
    float bandPos = fract(vWorldPos.y * 0.45 - uTime * 0.18 + age * 0.35) - 0.5;
    float band = exp(-(bandPos * bandPos) / 0.0045);
    col = tint * ((0.42 + 0.68 * sqrt(max(luma, 0.04))) * scan) +
          vec3(0.65, 0.94, 1.0) * (rim * 0.55 + band * 0.32);
    shapeMask = exp(-r2 * 2.4) * (1.0 - r2);
  } else if (uStyle == 1) {
    // Marble: sculpted alabaster stone with subtle height and dome shading.
    vec3 warmStone = vec3(0.84, 0.81, 0.76);
    vec3 coolSlate = vec3(0.48, 0.54, 0.62);
    vec3 stone = mix(warmStone, coolSlate, age * 0.75);
    float vein = 0.92 + 0.08 * sin(vWorldPos.x * 16.0 + vWorldPos.y * 11.0 + vWorldPos.z * 14.0);
    float heightGrad = clamp(0.62 + 0.38 * clamp(vWorldPos.y / 1.8, 0.0, 1.0), 0.55, 1.08);
    float light = 0.34 + 0.66 * impDiff;
    col = stone * (light * vein * heightGrad) + vec3(0.95, 0.97, 1.0) * (rim * 0.14);
    shapeMask = smoothstep(1.0, 0.45, r);
  } else if (uStyle == 2) {
    // Ghost: soft desaturated spectral afterimage with moonlit silhouette rim.
    vec3 desat = mix(vec3(luma), vRgb, 0.35);
    vec3 mist = mix(vec3(0.62, 0.80, 0.96), vec3(0.38, 0.52, 0.78), age);
    col = mix(desat, mist, 0.52) * (0.65 + 0.35 * impDiff) + mist * (rim * 0.38);
    shapeMask = smoothstep(1.0, 0.0, r);
    shapeMask *= shapeMask;
  } else {
    // Real: faithful RGB echo blending.
    col = vRgb * (0.82 + 0.24 * impDiff);
    shapeMask = smoothstep(1.0, 0.35, r);
  }

  // Optional horizontal chrono-slice accent plane when freezeSliceY is active.
  if (uHasFreezeSlice > 0.5) {
    float dy = abs(vWorldPos.y - uFreezeSliceY);
    float sliceGlow = exp(-(dy * dy) / 0.00045);
    col += vec3(0.32, 0.92, 1.15) * (sliceGlow * 0.85);
  }

  float a = sanitizeScalar(uAlpha * shapeMask, 1.0);
  if (a <= 0.002) discard;

  if (uStyle == 0) {
    fragColor = vec4(encodeAdditiveColor(col * a), a);
  } else {
    fragColor = vec4(encodeSceneColor(col), a);
  }
}
`;

// ---------------------------------------------------------------------------
// TimeTrailLayer: WebGL2 3D chronophotography motion trail ring buffer
// ---------------------------------------------------------------------------

function normalizeTrailStyle(style) {
  return style === 'marble' || style === 'ghost' || style === 'hologram'
    ? style
    : 'hologram';
}

function normalizeEchoStyle(style) {
  return style === 'real' || style === 'marble' || style === 'ghost' || style === 'hologram'
    ? style
    : 'hologram';
}

function makeTrailSlot(gl, maxPoints) {
  if (!gl) {
    return {
      vao: null,
      posBuf: null,
      rgbBuf: null,
      count: 0,
      hasRgb: false,
      timestampSec: -Infinity,
      seq: 0,
    };
  }
  const vao = gl.createVertexArray();
  const posBuf = gl.createBuffer();
  const rgbBuf = gl.createBuffer();

  gl.bindVertexArray(vao);

  gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
  gl.bufferData(gl.ARRAY_BUFFER, maxPoints * 12, gl.DYNAMIC_DRAW);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  gl.enableVertexAttribArray(0);

  gl.bindBuffer(gl.ARRAY_BUFFER, rgbBuf);
  gl.bufferData(gl.ARRAY_BUFFER, maxPoints * 3, gl.DYNAMIC_DRAW);
  gl.vertexAttribPointer(1, 3, gl.UNSIGNED_BYTE, true, 0, 0);
  gl.enableVertexAttribArray(1);

  gl.bindVertexArray(null);
  gl.bindBuffer(gl.ARRAY_BUFFER, null);

  return {
    vao,
    posBuf,
    rgbBuf,
    count: 0,
    hasRgb: false,
    timestampSec: -Infinity,
    seq: 0,
  };
}

export class TimeTrailLayer {
  /**
   * @param {WebGL2RenderingContext | null} gl
   * @param {object} [opts]
   */
  constructor(gl, opts = {}) {
    this.gl = gl || null;
    this._disposed = false;
    this._maxPointsPerSlot = Math.max(
      256,
      Math.floor(Number.isFinite(opts.maxPointsPerSlot)
        ? opts.maxPointsPerSlot
        : TIME_TRAIL_DEFAULT_MAX_POINTS),
    );

    this.enabled = Boolean(opts.enabled ?? false);
    this.maxGhosts = clamp(
      Math.round(Number.isFinite(opts.maxGhosts) ? opts.maxGhosts : 8),
      TIME_TRAIL_MIN_GHOSTS,
      TIME_TRAIL_MAX_GHOSTS,
    );
    this.intervalSec = clamp(
      Number.isFinite(opts.intervalSec) ? opts.intervalSec : TIME_TRAIL_DEFAULT_INTERVAL_SEC,
      TIME_TRAIL_MIN_INTERVAL_SEC,
      TIME_TRAIL_MAX_INTERVAL_SEC,
    );
    this.style = normalizeTrailStyle(opts.style);
    this.opacity = clamp(Number.isFinite(opts.opacity) ? opts.opacity : 0.72, 0, 1);
    this.timeFreeze = Boolean(opts.timeFreeze ?? false);
    this.freezeSliceY = Number.isFinite(opts.freezeSliceY) ? opts.freezeSliceY : null;
    this.pointSize = clamp(Number.isFinite(opts.pointSize) ? opts.pointSize : 1.0, 0.25, 4.0);

    // Pre-allocated ring buffer of 12 GPU VBO slots + 1 dedicated echo slot.
    this._slots = new Array(TIME_TRAIL_MAX_GHOSTS);
    for (let i = 0; i < TIME_TRAIL_MAX_GHOSTS; i++) {
      this._slots[i] = makeTrailSlot(this.gl, this._maxPointsPerSlot);
    }
    this._echoSlot = makeTrailSlot(this.gl, this._maxPointsPerSlot);

    // Pre-allocated CPU scratch buffers for stride downsampling when count > maxPointsPerSlot.
    this._scratchPos = new Float32Array(this._maxPointsPerSlot * 3);
    this._scratchRgb = new Uint8Array(this._maxPointsPerSlot * 3);

    this._writeHead = 0;
    this._filledCount = 0;
    this._lastCaptureSec = -Infinity;
    this._captureSeq = 0;

    this._prog = null;
    this._maxPointSize = 64.0;
    if (this.gl) {
      this._prog = createProgram(this.gl, 'time_trail', TIME_TRAIL_VS, TIME_TRAIL_FS);
      const range = typeof this.gl.getParameter === 'function'
        ? this.gl.getParameter(this.gl.ALIASED_POINT_SIZE_RANGE)
        : null;
      if (range && range.length >= 2 && Number.isFinite(range[1]) && range[1] > 0) {
        this._maxPointSize = Math.max(16.0, range[1]);
      }
    }
  }

  get maxPointsPerSlot() {
    return this._maxPointsPerSlot;
  }

  _syncOptions(state) {
    if (!state || typeof state !== 'object') return;
    if (state.enabled !== undefined) this.enabled = Boolean(state.enabled);
    if (Number.isFinite(state.maxGhosts)) {
      this.maxGhosts = clamp(Math.round(state.maxGhosts), TIME_TRAIL_MIN_GHOSTS, TIME_TRAIL_MAX_GHOSTS);
    }
    if (Number.isFinite(state.intervalSec)) {
      this.intervalSec = clamp(state.intervalSec, TIME_TRAIL_MIN_INTERVAL_SEC, TIME_TRAIL_MAX_INTERVAL_SEC);
    }
    if (state.style !== undefined) this.style = normalizeTrailStyle(state.style);
    if (Number.isFinite(state.opacity)) this.opacity = clamp(state.opacity, 0, 1);
    if (state.timeFreeze !== undefined) this.timeFreeze = Boolean(state.timeFreeze);
    if (state.freezeSliceY !== undefined) {
      this.freezeSliceY = Number.isFinite(state.freezeSliceY) ? state.freezeSliceY : null;
    }
    if (Number.isFinite(state.pointSize)) {
      this.pointSize = clamp(state.pointSize, 0.25, 4.0);
    }
  }

  _uploadToSlot(slot, positions, rgb, count) {
    const maxPts = this._maxPointsPerSlot;
    const availPos = Math.floor(positions.length / 3);
    const nIn = Math.min(Math.floor(count), availPos);
    if (nIn <= 0) {
      slot.count = 0;
      slot.hasRgb = false;
      return 0;
    }

    const hasRgb = Boolean(rgb && rgb.length >= nIn * 3);
    let uploadPos;
    let uploadRgb = null;
    let outCount = nIn;

    if (nIn <= maxPts) {
      const elem = nIn * 3;
      uploadPos = positions.length === elem ? positions : positions.subarray(0, elem);
      if (hasRgb) {
        uploadRgb = rgb.length === elem ? rgb : rgb.subarray(0, elem);
      }
    } else {
      outCount = maxPts;
      const step = nIn / maxPts;
      const dstPos = this._scratchPos;
      const dstRgb = this._scratchRgb;
      for (let i = 0; i < maxPts; i++) {
        const srcIdx = Math.min(nIn - 1, Math.floor(i * step)) * 3;
        const dstIdx = i * 3;
        dstPos[dstIdx] = positions[srcIdx];
        dstPos[dstIdx + 1] = positions[srcIdx + 1];
        dstPos[dstIdx + 2] = positions[srcIdx + 2];
        if (hasRgb) {
          dstRgb[dstIdx] = rgb[srcIdx];
          dstRgb[dstIdx + 1] = rgb[srcIdx + 1];
          dstRgb[dstIdx + 2] = rgb[srcIdx + 2];
        }
      }
      uploadPos = dstPos;
      uploadRgb = hasRgb ? dstRgb : null;
    }

    const gl = this.gl;
    if (gl && slot.posBuf) {
      gl.bindBuffer(gl.ARRAY_BUFFER, slot.posBuf);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, uploadPos);
      if (hasRgb && slot.rgbBuf) {
        gl.bindBuffer(gl.ARRAY_BUFFER, slot.rgbBuf);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, uploadRgb);
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
    }

    slot.count = outCount;
    slot.hasRgb = hasRgb;
    return outCount;
  }

  /**
   * Capture a live or demo point cloud snapshot into the next ring slot if
   * `enabled`, not `timeFreeze`, and at least `intervalSec` has elapsed since
   * the previous capture. Returns `true` if a snapshot was captured.
   */
  capture(positions, rgb, count, nowSec) {
    if (this._disposed || !this.enabled || this.timeFreeze) return false;
    if (!positions || !(count > 0)) return false;

    const t = Number.isFinite(nowSec) ? nowSec : 0;
    const minInterval = clamp(
      this.intervalSec,
      TIME_TRAIL_MIN_INTERVAL_SEC,
      TIME_TRAIL_MAX_INTERVAL_SEC,
    );

    if (this._filledCount > 0 && Number.isFinite(this._lastCaptureSec)) {
      if (t >= this._lastCaptureSec && (t - this._lastCaptureSec) < (minInterval - 1e-6)) {
        return false;
      }
    }

    const slot = this._slots[this._writeHead];
    const uploaded = this._uploadToSlot(slot, positions, rgb, count);
    if (uploaded <= 0) return false;

    slot.timestampSec = t;
    slot.seq = ++this._captureSeq;
    this._writeHead = (this._writeHead + 1) % TIME_TRAIL_MAX_GHOSTS;
    if (this._filledCount < TIME_TRAIL_MAX_GHOSTS) {
      this._filledCount++;
    }
    this._lastCaptureSec = t;
    return true;
  }

  /** Clear all captured ghost snapshots without freeing pre-allocated VBOs. */
  clear() {
    for (let i = 0; i < this._slots.length; i++) {
      this._slots[i].count = 0;
      this._slots[i].hasRgb = false;
      this._slots[i].timestampSec = -Infinity;
      this._slots[i].seq = 0;
    }
    this._echoSlot.count = 0;
    this._echoSlot.hasRgb = false;
    this._writeHead = 0;
    this._filledCount = 0;
    this._lastCaptureSec = -Infinity;
  }

  /** Number of active ghosts currently eligible to render (clamped by `maxGhosts`). */
  getActiveGhostCount() {
    const cap = clamp(Math.round(this.maxGhosts), TIME_TRAIL_MIN_GHOSTS, TIME_TRAIL_MAX_GHOSTS);
    return Math.min(this._filledCount, cap);
  }

  /**
   * Read-only snapshot metadata for `ageIndex` (`0` = newest, `active - 1` = oldest).
   * Returns `null` if out of range.
   */
  getSnapshotInfo(ageIndex) {
    const active = this.getActiveGhostCount();
    if (!Number.isFinite(ageIndex) || ageIndex < 0 || ageIndex >= active) return null;
    const age = Math.floor(ageIndex);
    const slotIdx = (this._writeHead - 1 - age + TIME_TRAIL_MAX_GHOSTS * 2) % TIME_TRAIL_MAX_GHOSTS;
    const slot = this._slots[slotIdx];
    return {
      slotIndex: slotIdx,
      ageIndex: age,
      count: slot.count,
      hasRgb: slot.hasRgb,
      timestampSec: slot.timestampSec,
      seq: slot.seq,
      alpha: computeGhostAlpha(age, active, this.opacity),
    };
  }

  _bindSharedUniforms(viewProj, state) {
    const gl = this.gl;
    const u = this._prog.u;
    const captureMat = (state && state.captureMat) || IDENTITY_M4;
    const camPos = (state && state.camPos) || [0, 1.6, 4.0];
    const projScale = Number.isFinite(state && state.projScale) ? state.projScale : 600.0;
    const dpr = Math.max(Number.isFinite(state && state.dpr) ? state.dpr : 1.0, 0.5);
    const timeSec = Number.isFinite(state && state.time) ? state.time : 0.0;
    const hasSlice = Number.isFinite(this.freezeSliceY);

    gl.useProgram(this._prog.prog);
    if (u.uViewProj != null) gl.uniformMatrix4fv(u.uViewProj, false, viewProj);
    if (u.uCaptureMat != null) gl.uniformMatrix4fv(u.uCaptureMat, false, captureMat);
    if (u.uCamPos != null) gl.uniform3f(u.uCamPos, camPos[0], camPos[1], camPos[2]);
    if (u.uProjScale != null) gl.uniform1f(u.uProjScale, projScale);
    if (u.uDpr != null) gl.uniform1f(u.uDpr, dpr);
    if (u.uMaxPointSize != null) gl.uniform1f(u.uMaxPointSize, this._maxPointSize);
    if (u.uPointSize != null) gl.uniform1f(u.uPointSize, this.pointSize);
    if (u.uTime != null) gl.uniform1f(u.uTime, timeSec);
    if (u.uHasFreezeSlice != null) gl.uniform1f(u.uHasFreezeSlice, hasSlice ? 1.0 : 0.0);
    if (u.uFreezeSliceY != null) gl.uniform1f(u.uFreezeSliceY, hasSlice ? this.freezeSliceY : 0.0);

    bindDirectOutputUniforms(
      gl,
      u,
      Boolean(state && state.directOutput),
      Number.isFinite(state && state.exposure) ? state.exposure : 1.0,
    );
  }

  _drawSlot(slot, styleIdx, alpha, ageNorm) {
    const gl = this.gl;
    const u = this._prog.u;
    if (!slot || slot.count <= 0 || alpha <= 0.001) return false;

    if (styleIdx === 0) {
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
    } else {
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    }

    if (u.uStyle != null) gl.uniform1i(u.uStyle, styleIdx);
    if (u.uAlpha != null) gl.uniform1f(u.uAlpha, alpha);
    if (u.uAgeNorm != null) gl.uniform1f(u.uAgeNorm, ageNorm);

    gl.bindVertexArray(slot.vao);
    if (slot.hasRgb) {
      gl.enableVertexAttribArray(1);
    } else {
      gl.disableVertexAttribArray(1);
      gl.vertexAttrib3f(1, 0.88, 0.94, 1.0);
    }
    gl.drawArrays(gl.POINTS, 0, slot.count);
    return true;
  }

  /**
   * Render all active chronophotography ghost snapshots (oldest to newest).
   * Restores canonical GL state cleanly without synchronous readbacks.
   * Returns the number of ghost slots drawn.
   */
  render(viewProj, state = {}) {
    this._syncOptions(state);
    if (this._disposed || !this.gl || !this._prog || !viewProj) return 0;

    const active = this.enabled ? this.getActiveGhostCount() : 0;
    const echoBatches = state && Array.isArray(state.echoBatches) ? state.echoBatches : null;
    const hasEchoes = Boolean(echoBatches && echoBatches.length > 0);
    if (active <= 0 && !hasEchoes) return 0;

    const gl = this.gl;
    let drawn = 0;

    try {
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.depthMask(false);
      gl.enable(gl.BLEND);
      gl.disable(gl.CULL_FACE);

      this._bindSharedUniforms(viewProj, state);

      if (active > 0) {
        const styleIdx = STYLE_TO_INDEX[normalizeTrailStyle(this.style)] ?? 0;
        const denom = Math.max(1, active - 1);
        // Painter's order: draw oldest ghost first, newest ghost last.
        for (let age = active - 1; age >= 0; age--) {
          const slotIdx = (this._writeHead - 1 - age + TIME_TRAIL_MAX_GHOSTS * 2) % TIME_TRAIL_MAX_GHOSTS;
          const slot = this._slots[slotIdx];
          if (slot.count <= 0) continue;
          const alpha = computeGhostAlpha(age, active, this.opacity);
          const ageNorm = active > 1 ? age / denom : 0.0;
          if (this._drawSlot(slot, styleIdx, alpha, ageNorm)) {
            drawn++;
          }
        }
      }

      if (hasEchoes) {
        for (let i = 0; i < echoBatches.length; i++) {
          const batch = echoBatches[i];
          if (!batch || !batch.positions || !(batch.count > 0)) continue;
          const uploaded = this._uploadToSlot(this._echoSlot, batch.positions, batch.rgb, batch.count);
          if (uploaded <= 0) continue;
          const styleIdx = STYLE_TO_INDEX[normalizeEchoStyle(batch.style)] ?? 0;
          const alpha = clamp(Number.isFinite(batch.opacity) ? batch.opacity : 0.78, 0, 1);
          if (this._drawSlot(this._echoSlot, styleIdx, alpha, 0.25)) {
            drawn++;
          }
        }
      }
    } finally {
      restoreDefaultDrawState(gl);
    }

    return drawn;
  }

  /**
   * Render active echo frame batches returned by `MultiEchoManager.step(dtSec)`
   * using the pre-allocated echo VBO slot (zero per-frame GL allocations).
   */
  renderEchoBatches(viewProj, batches, state = {}) {
    if (this._disposed || !this.gl || !this._prog || !viewProj) return 0;
    if (!Array.isArray(batches) || batches.length === 0) return 0;

    const gl = this.gl;
    let drawn = 0;

    try {
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.depthMask(false);
      gl.enable(gl.BLEND);
      gl.disable(gl.CULL_FACE);

      this._bindSharedUniforms(viewProj, state);

      for (let i = 0; i < batches.length; i++) {
        const batch = batches[i];
        if (!batch || !batch.positions || !(batch.count > 0)) continue;
        const uploaded = this._uploadToSlot(this._echoSlot, batch.positions, batch.rgb, batch.count);
        if (uploaded <= 0) continue;
        const styleIdx = STYLE_TO_INDEX[normalizeEchoStyle(batch.style)] ?? 0;
        const alpha = clamp(Number.isFinite(batch.opacity) ? batch.opacity : 0.78, 0, 1);
        if (this._drawSlot(this._echoSlot, styleIdx, alpha, 0.25)) {
          drawn++;
        }
      }
    } finally {
      restoreDefaultDrawState(gl);
    }

    return drawn;
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    const gl = this.gl;
    if (gl) {
      for (let i = 0; i < this._slots.length; i++) {
        const s = this._slots[i];
        if (s.vao) gl.deleteVertexArray(s.vao);
        if (s.posBuf) gl.deleteBuffer(s.posBuf);
        if (s.rgbBuf) gl.deleteBuffer(s.rgbBuf);
        s.vao = null;
        s.posBuf = null;
        s.rgbBuf = null;
        s.count = 0;
      }
      if (this._echoSlot) {
        if (this._echoSlot.vao) gl.deleteVertexArray(this._echoSlot.vao);
        if (this._echoSlot.posBuf) gl.deleteBuffer(this._echoSlot.posBuf);
        if (this._echoSlot.rgbBuf) gl.deleteBuffer(this._echoSlot.rgbBuf);
        this._echoSlot.vao = null;
        this._echoSlot.posBuf = null;
        this._echoSlot.rgbBuf = null;
        this._echoSlot.count = 0;
      }
      if (this._prog && this._prog.prog) {
        gl.deleteProgram(this._prog.prog);
      }
    }
    this._prog = null;
    this.gl = null;
  }
}

// ---------------------------------------------------------------------------
// MultiEchoManager: 1..4 simultaneous recorded CprPlayer echo slots
// ---------------------------------------------------------------------------

function readJoint3(joints, id) {
  if (!joints || typeof joints !== 'object') return null;
  const j = joints[id] ?? joints[String(id)];
  if (!j || j.length < 3) return null;
  const x = j[0];
  const y = j[1];
  const z = j[2];
  const conf = j.length >= 4 && Number.isFinite(j[3]) ? j[3] : 1.0;
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z) || conf < MIN_JOINT_CONF) {
    return null;
  }
  return [x, y, z];
}

function computeHeadPoseFromSkeleton(joints, offsetX, offsetZ, mirror) {
  if (!joints) return null;
  let sx = 0;
  let sy = 0;
  let sz = 0;
  let nHead = 0;
  for (let i = 0; i < HEAD_JOINT_IDS.length; i++) {
    const p = readJoint3(joints, HEAD_JOINT_IDS[i]);
    if (p) {
      sx += p[0];
      sy += p[1];
      sz += p[2];
      nHead++;
    }
  }
  if (nHead === 0) return null;

  const localX = sx / nHead;
  const localY = sy / nHead;
  const localZ = sz / nHead;

  // Compute local facing direction before mirroring so handedness stays exact.
  let fwd = null;
  const nose = readJoint3(joints, 0);
  const lEar = readJoint3(joints, 3);
  const rEar = readJoint3(joints, 4);
  if (nose && lEar && rEar) {
    const midX = (lEar[0] + rEar[0]) * 0.5;
    const midZ = (lEar[2] + rEar[2]) * 0.5;
    const dx = nose[0] - midX;
    const dz = nose[2] - midZ;
    if (Math.hypot(dx, dz) > 0.015) {
      fwd = v3Norm([dx, 0, dz], [0, 0, 1]);
    }
  }
  if (!fwd) {
    const lSh = readJoint3(joints, 5);
    const rSh = readJoint3(joints, 6);
    if (lSh && rSh) {
      // Right-handed Y-up: person facing +Z has left shoulder at +X, right shoulder at -X.
      // up x (rSh - lSh) points forward.
      const bx = rSh[0] - lSh[0];
      const bz = rSh[2] - lSh[2];
      const fx = bz;
      const fz = -bx;
      if (Math.hypot(fx, fz) > 0.02) {
        fwd = v3Norm([fx, 0, fz], [0, 0, 1]);
      }
    }
  }
  if (!fwd) {
    fwd = [0, 0, 1];
  }

  const signX = mirror ? -1.0 : 1.0;
  const ox = Number.isFinite(offsetX) ? offsetX : 0.0;
  const oz = Number.isFinite(offsetZ) ? offsetZ : 0.0;

  return {
    position: [localX * signX + ox, localY, localZ + oz],
    forward: v3Norm([fwd[0] * signX, fwd[1], fwd[2]], [0, 0, 1]),
    up: [0, 1, 0],
    source: 'skeleton',
  };
}

function computeHeadPoseFromCloud(positions, count, prevCentroid, prevForward) {
  if (!positions || !(count > 0)) return null;
  const step = count > 2048 ? Math.floor(count / 2048) : 1;
  let sx = 0;
  let sy = 0;
  let sz = 0;
  let maxY = -Infinity;
  let n = 0;

  for (let i = 0; i < count; i += step) {
    const i3 = i * 3;
    const x = positions[i3];
    const y = positions[i3 + 1];
    const z = positions[i3 + 2];
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
    sx += x;
    sy += y;
    sz += z;
    if (y > maxY) maxY = y;
    n++;
  }
  if (n === 0) return null;

  const cx = sx / n;
  const cy = sy / n;
  const cz = sz / n;
  // Approximate eye/head height in upper portion of the point cloud.
  const headY = maxY > cy ? cy + (maxY - cy) * 0.78 : cy;

  let fwd = prevForward && v3IsFinite(prevForward)
    ? [prevForward[0], prevForward[1], prevForward[2]]
    : [0, 0, 1];
  if (prevCentroid && v3IsFinite(prevCentroid)) {
    const dx = cx - prevCentroid[0];
    const dz = cz - prevCentroid[2];
    const dist = Math.hypot(dx, dz);
    if (dist > 0.008 && dist < 1.5) {
      const vx = dx / dist;
      const vz = dz / dist;
      fwd = v3Norm([fwd[0] * 0.75 + vx * 0.25, 0, fwd[2] * 0.75 + vz * 0.25], [0, 0, 1]);
    }
  }

  return {
    centroid: [cx, cy, cz],
    pose: {
      position: [cx, headY, cz],
      forward: fwd,
      up: [0, 1, 0],
      source: 'centroid',
    },
  };
}

function ensureFloat32Cap(buf, needed) {
  if (buf && buf.length >= needed) return buf;
  const next = Math.max(needed, buf ? Math.ceil(buf.length * 1.35) : 0, 4096);
  return new Float32Array(next);
}

function ensureUint8Cap(buf, needed) {
  if (buf && buf.length >= needed) return buf;
  const next = Math.max(needed, buf ? Math.ceil(buf.length * 1.35) : 0, 4096);
  return new Uint8Array(next);
}

export class MultiEchoManager {
  constructor({ maxSlots = MAX_ECHO_SLOTS } = {}) {
    this._maxSlots = clamp(Math.floor(Number.isFinite(maxSlots) ? maxSlots : MAX_ECHO_SLOTS), 1, MAX_ECHO_SLOTS);
    this._slots = new Map();
    this._order = [];
    this._nextAutoId = 1;
    this._batchesOut = [];
  }

  get maxSlots() {
    return this._maxSlots;
  }

  getCount() {
    return this._slots.size;
  }

  _publicSlotView(slot) {
    return {
      id: slot.id,
      name: slot.name,
      speed: slot.speed,
      opacity: slot.opacity,
      style: slot.style,
      offsetX: slot.offsetX,
      offsetZ: slot.offsetZ,
      mirror: slot.mirror,
      enabled: slot.enabled,
      paused: slot.paused,
      timeSec: slot.timeSec,
      count: slot.outCount,
    };
  }

  /**
   * Add a simultaneous recorded echo slot (1..4 max).
   * `player` is typically a `CprPlayer` instance (or any duck-typed player with
   * `update(dtSec, onFrame)`). Returns the public echo descriptor or `null` if
   * at max capacity.
   */
  addEcho({
    id = null,
    name = '',
    player = null,
    speed = 1.0,
    opacity = 0.78,
    style = 'hologram',
    offsetX = 0.0,
    offsetZ = 0.0,
    mirror = false,
    enabled = true,
    loop = true,
    timeOffsetSec = null,
    skeleton = null,
  } = {}) {
    if (!player || typeof player.update !== 'function') {
      throw new TypeError('MultiEchoManager.addEcho requires a player with update(dtSec, onFrame)');
    }

    const echoId = id !== null && id !== undefined && String(id).trim() !== ''
      ? String(id).trim()
      : `echo-${this._nextAutoId++}`;

    const replacing = this._slots.has(echoId);
    if (!replacing && this._slots.size >= this._maxSlots) {
      return null;
    }

    const normSpeed = clamp(Number.isFinite(speed) ? speed : 1.0, 0, 4.0);
    const normOpacity = clamp(Number.isFinite(opacity) ? opacity : 0.78, 0, 1);
    const normStyle = normalizeEchoStyle(style);
    const ox = Number.isFinite(offsetX) ? offsetX : 0.0;
    const oz = Number.isFinite(offsetZ) ? offsetZ : 0.0;

    if (typeof player.setLoop === 'function') player.setLoop(Boolean(loop));
    if (typeof player.setSpeed === 'function') player.setSpeed(normSpeed);
    if (Number.isFinite(timeOffsetSec) && timeOffsetSec >= 0 && typeof player.seek === 'function') {
      player.seek(timeOffsetSec);
    }
    if (typeof player.getState === 'function' && typeof player.play === 'function') {
      const st = player.getState();
      if (st && st.loaded && !st.playing) {
        player.play();
      }
    }

    const slot = {
      id: echoId,
      name: typeof name === 'string' && name.trim() ? name.trim() : echoId,
      player,
      speed: normSpeed,
      opacity: normOpacity,
      style: normStyle,
      offsetX: ox,
      offsetZ: oz,
      mirror: Boolean(mirror),
      enabled: Boolean(enabled),
      paused: false,
      timeSec: Number.isFinite(timeOffsetSec) ? timeOffsetSec : 0,
      skeleton: skeleton || null,
      sensorFrames: new Map(), // sid -> { rawPos, rawRgb, count, hasRgb, unprojScratch }
      mergedPos: new Float32Array(0),
      mergedRgb: new Uint8Array(0),
      outCount: 0,
      outHasRgb: false,
      dirtyTransform: true,
      prevCentroid: null,
      headPose: null,
      batchObj: {
        id: echoId,
        name: typeof name === 'string' && name.trim() ? name.trim() : echoId,
        positions: null,
        rgb: null,
        count: 0,
        style: normStyle,
        opacity: normOpacity,
        speed: normSpeed,
        offsetX: ox,
        offsetZ: oz,
        mirror: Boolean(mirror),
        timeSec: 0,
        headPose: null,
      },
    };

    this._slots.set(echoId, slot);
    if (!replacing) {
      this._order.push(echoId);
    }
    return this._publicSlotView(slot);
  }

  removeEcho(id) {
    const key = String(id);
    if (!this._slots.has(key)) return false;
    this._slots.delete(key);
    const idx = this._order.indexOf(key);
    if (idx >= 0) this._order.splice(idx, 1);
    return true;
  }

  updateEcho(id, patch = {}) {
    const slot = this._slots.get(String(id));
    if (!slot || !patch || typeof patch !== 'object') return null;

    let transformChanged = false;
    if (typeof patch.name === 'string' && patch.name.trim()) {
      slot.name = patch.name.trim();
    }
    if (Number.isFinite(patch.speed)) {
      slot.speed = clamp(patch.speed, 0, 4.0);
      if (typeof slot.player.setSpeed === 'function') {
        slot.player.setSpeed(slot.speed);
      }
    }
    if (Number.isFinite(patch.opacity)) {
      slot.opacity = clamp(patch.opacity, 0, 1);
    }
    if (patch.style !== undefined) {
      slot.style = normalizeEchoStyle(patch.style);
    }
    if (Number.isFinite(patch.offsetX) && patch.offsetX !== slot.offsetX) {
      slot.offsetX = patch.offsetX;
      transformChanged = true;
    }
    if (Number.isFinite(patch.offsetZ) && patch.offsetZ !== slot.offsetZ) {
      slot.offsetZ = patch.offsetZ;
      transformChanged = true;
    }
    if (patch.mirror !== undefined && Boolean(patch.mirror) !== slot.mirror) {
      slot.mirror = Boolean(patch.mirror);
      transformChanged = true;
    }
    if (patch.enabled !== undefined) {
      slot.enabled = Boolean(patch.enabled);
    }
    if (patch.paused !== undefined) {
      slot.paused = Boolean(patch.paused);
    }
    if (patch.skeleton !== undefined) {
      slot.skeleton = patch.skeleton;
      transformChanged = true;
    }

    if (transformChanged) {
      slot.dirtyTransform = true;
    }
    return this._publicSlotView(slot);
  }

  getEcho(id) {
    const slot = this._slots.get(String(id));
    return slot ? this._publicSlotView(slot) : null;
  }

  getEchoes() {
    const out = [];
    for (let i = 0; i < this._order.length; i++) {
      const slot = this._slots.get(this._order[i]);
      if (slot) out.push(this._publicSlotView(slot));
    }
    return out;
  }

  clear() {
    this._slots.clear();
    this._order.length = 0;
    this._batchesOut.length = 0;
  }

  _ingestEchoFrame(slot, parsedFrame, calib, entry) {
    if (!parsedFrame) return;
    const sid = Number.isFinite(parsedFrame.sensorId)
      ? parsedFrame.sensorId
      : (entry && Number.isFinite(entry.sensorId) ? entry.sensorId : 0);

    let sRec = slot.sensorFrames.get(sid);
    if (!sRec) {
      sRec = {
        rawPos: new Float32Array(0),
        rawRgb: new Uint8Array(0),
        count: 0,
        hasRgb: false,
        unprojScratch: new Float32Array(0),
      };
      slot.sensorFrames.set(sid, sRec);
    }

    if (parsedFrame.skeleton) {
      slot.skeleton = parsedFrame.skeleton;
    } else if (entry && entry.skeleton) {
      slot.skeleton = entry.skeleton;
    }

    let srcPos = null;
    let srcRgb = null;
    let count = 0;

    if (parsedFrame.kind === 'xyz' || (parsedFrame.positions && parsedFrame.kind !== 'depth')) {
      srcPos = parsedFrame.positions;
      srcRgb = parsedFrame.rgb || null;
      count = Math.min(
        Number.isFinite(parsedFrame.count) ? Math.floor(parsedFrame.count) : Math.floor((srcPos ? srcPos.length : 0) / 3),
        Math.floor((srcPos ? srcPos.length : 0) / 3),
      );
    } else if (parsedFrame.kind === 'depth') {
      const needFloats = Math.max(0, (parsedFrame.count | 0) * 3);
      if (needFloats > 0) {
        sRec.unprojScratch = ensureFloat32Cap(sRec.unprojScratch, needFloats);
      }
      const xyz = ensureFrameXyz(parsedFrame, calib, { outPositions: sRec.unprojScratch });
      if (xyz && xyz.positions && xyz.count > 0) {
        srcPos = xyz.positions;
        srcRgb = xyz.rgb || null;
        count = xyz.count;
      }
    }

    if (!srcPos || count <= 0) {
      sRec.count = 0;
      sRec.hasRgb = false;
      slot.dirtyTransform = true;
      return;
    }

    const elem = count * 3;
    sRec.rawPos = ensureFloat32Cap(sRec.rawPos, elem);
    sRec.rawPos.set(srcPos.length === elem ? srcPos : srcPos.subarray(0, elem), 0);

    if (srcRgb && srcRgb.length >= elem) {
      sRec.rawRgb = ensureUint8Cap(sRec.rawRgb, elem);
      sRec.rawRgb.set(srcRgb.length === elem ? srcRgb : srcRgb.subarray(0, elem), 0);
      sRec.hasRgb = true;
    } else {
      sRec.hasRgb = false;
    }
    sRec.count = count;
    slot.dirtyTransform = true;
  }

  _rebuildSlotCloud(slot) {
    let total = 0;
    let anyRgb = false;
    for (const sRec of slot.sensorFrames.values()) {
      if (sRec.count > 0) {
        total += sRec.count;
        if (sRec.hasRgb) anyRgb = true;
      }
    }

    slot.outCount = total;
    slot.outHasRgb = anyRgb;
    slot.dirtyTransform = false;

    if (total <= 0) {
      slot.headPose = computeHeadPoseFromSkeleton(
        slot.skeleton,
        slot.offsetX,
        slot.offsetZ,
        slot.mirror,
      );
      return;
    }

    const totalElem = total * 3;
    slot.mergedPos = ensureFloat32Cap(slot.mergedPos, totalElem);
    if (anyRgb) {
      slot.mergedRgb = ensureUint8Cap(slot.mergedRgb, totalElem);
    }

    let cursor = 0;
    for (const sRec of slot.sensorFrames.values()) {
      const n = sRec.count;
      if (n <= 0) continue;
      const dstOffset = cursor * 3;
      const elem = n * 3;
      const dstSlice = slot.mergedPos.subarray(dstOffset, dstOffset + elem);
      transformEchoPoints(sRec.rawPos, dstSlice, n, slot.offsetX, slot.offsetZ, slot.mirror);
      if (anyRgb) {
        if (sRec.hasRgb) {
          slot.mergedRgb.set(sRec.rawRgb.subarray(0, elem), dstOffset);
        } else {
          slot.mergedRgb.fill(230, dstOffset, dstOffset + elem);
        }
      }
      cursor += n;
    }

    const skelPose = computeHeadPoseFromSkeleton(
      slot.skeleton,
      slot.offsetX,
      slot.offsetZ,
      slot.mirror,
    );
    if (skelPose) {
      slot.headPose = skelPose;
      return;
    }

    const prevFwd = slot.headPose ? slot.headPose.forward : null;
    const est = computeHeadPoseFromCloud(slot.mergedPos, total, slot.prevCentroid, prevFwd);
    if (est) {
      slot.prevCentroid = est.centroid;
      slot.headPose = est.pose;
    }
  }

  /**
   * Advance all active echo players by `dtSec` seconds and return the array of
   * active echo frame batches in room coordinates.
   */
  step(dtSec) {
    const dt = Number.isFinite(dtSec) && dtSec > 0 ? dtSec : 0;
    const out = this._batchesOut;
    out.length = 0;

    for (let i = 0; i < this._order.length; i++) {
      const slot = this._slots.get(this._order[i]);
      if (!slot || !slot.enabled) continue;

      if (!slot.paused) {
        slot.player.update(dt, (parsedFrame, calib, entry) => {
          this._ingestEchoFrame(slot, parsedFrame, calib, entry);
        });
        if (typeof slot.player.getState === 'function') {
          const st = slot.player.getState();
          if (st && Number.isFinite(st.time)) {
            slot.timeSec = st.time;
          }
        } else {
          slot.timeSec += dt * slot.speed;
        }
      }

      if (slot.dirtyTransform) {
        this._rebuildSlotCloud(slot);
      }

      if (slot.outCount > 0) {
        const elem = slot.outCount * 3;
        const b = slot.batchObj;
        b.id = slot.id;
        b.name = slot.name;
        b.positions = slot.mergedPos.subarray(0, elem);
        b.rgb = slot.outHasRgb ? slot.mergedRgb.subarray(0, elem) : null;
        b.count = slot.outCount;
        b.style = slot.style;
        b.opacity = slot.opacity;
        b.speed = slot.speed;
        b.offsetX = slot.offsetX;
        b.offsetZ = slot.offsetZ;
        b.mirror = slot.mirror;
        b.timeSec = slot.timeSec;
        b.headPose = slot.headPose
          ? {
              position: [slot.headPose.position[0], slot.headPose.position[1], slot.headPose.position[2]],
              forward: [slot.headPose.forward[0], slot.headPose.forward[1], slot.headPose.forward[2]],
              up: [0, 1, 0],
              source: slot.headPose.source,
            }
          : null;
        out.push(b);
      }
    }

    return out;
  }

  /**
   * Return the 3D head pose (`{ position, forward, up, source }`) of an echo
   * slot (or the first active echo with a pose if `id` is omitted) for
   * perspective switching (`echo_eyes`).
   */
  getEchoHeadPose(id = null) {
    let slot = null;
    if (id !== null && id !== undefined) {
      slot = this._slots.get(String(id)) || null;
      if (!slot) return null;
      if (slot.dirtyTransform) this._rebuildSlotCloud(slot);
      if (!slot.headPose) return null;
    } else {
      for (let i = 0; i < this._order.length; i++) {
        const cand = this._slots.get(this._order[i]);
        if (!cand || !cand.enabled) continue;
        if (cand.dirtyTransform) this._rebuildSlotCloud(cand);
        if (cand.headPose) {
          slot = cand;
          break;
        }
      }
      if (!slot) return null;
    }

    const hp = slot.headPose;
    return {
      id: slot.id,
      position: [hp.position[0], hp.position[1], hp.position[2]],
      forward: [hp.forward[0], hp.forward[1], hp.forward[2]],
      up: [0, 1, 0],
      source: hp.source,
    };
  }
}
