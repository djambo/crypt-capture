// Pure WebGL2 ping-pong FBO GPU particle field (replaces Three.js GPUComputationRenderer).
//
// Simulation runs in capture space (p_cap) across three ping-pong float FBOs:
// - pos: [x, y, z, life]  (life in (0, 1] alive counting down; (-1, 0] dormant counting up)
// - vel: [vx, vy, vz, seed]
// - col: [r, g, b, 1]     (linear RGB, decoded once from sRGB RGBA8 homeCol at birth)
//
// Rendering draws gl.POINTS for only the active prefix (0..activeCount-1) using
// gl_VertexID (no UV/rank VBO), transforms p_cap by ctx.captureMat, supports shared
// world-space lighting (spotlight + VR flashlight), WebXR direct output, and
// additive / normal / multiply blending.

import { clamp, m4Identity, v3IsFinite } from './math3d.js';
import { srgbToLin3 } from './palette.js';
import {
  createDataTexture,
  createFullscreenVao,
  createPingPongFbo,
  createProgram,
  detectFloatRenderFormat,
  restoreDefaultDrawState,
  withOffscreenPass,
} from './gl_utils.js';
import {
  COMMON_MATH,
  DIRECT_OUT_GLSL,
  FULLSCREEN_VS,
  HEADER,
  LIGHTING_GLSL,
  bindDirectOutputUniforms,
  bindLightingUniforms,
} from './shader_common.js';

const MAX_DT = 0.05;
const MIN_DENSITY = 0.01;
const MAX_DENSITY = 3.0;
const BLEND_MODE_INDEX = {
  additive: 0,
  normal: 1,
  multiply: 2,
};
const IDENTITY_M4 = m4Identity();

// Defaults matching ~/crypt World.js SUBJECT_PARTICLE_OPTS (recommended textureSize: 256).
export const SUBJECT_PARTICLE_DEFAULTS = Object.freeze({
  enabled: false,
  density: 1.0,
  size: 0.04,
  lifetime: 1.4,
  gravity: 0.7,
  spread: 0.45,
  flow: 0.0,
  damping: 0.99,
  returnHome: 2.0,
  colorFromCloud: true,
  tint: Object.freeze([1.0, 200 / 255, 160 / 255]), // sRGB 0xffc8a0
  lighting: true,
  lightStrength: 1.2,
  blend: 'additive',
  repelRadius: 0.18,
  repelStrength: 6.0,
});

// Defaults matching ~/crypt World.js envParticles (recommended textureSize: 512).
export const ENV_PARTICLE_DEFAULTS = Object.freeze({
  enabled: false,
  density: 1.0,
  size: 0.04,
  lifetime: 3.0,
  gravity: 0.05,
  spread: 0.2,
  flow: 0.0,
  damping: 0.995,
  returnHome: 1.5,
  colorFromCloud: true,
  tint: Object.freeze([191 / 255, 232 / 255, 1.0]), // sRGB 0xbfe8ff
  lighting: true,
  lightStrength: 1.2,
  blend: 'additive',
  repelRadius: 0.18,
  repelStrength: 6.0,
});

// Per-particle countdown rate varied +-50% by a stable per-texel hash so births
// stay evenly spread and pos/vel/col compute passes agree on the exact birth step.
const PARTICLE_RATE_GLSL = `
float particleRate(vec2 uv, float base) {
  return base * (0.5 + hash21(uv + vec2(5.0, 5.0)));
}
`;

export const PARTICLE_POSITION_FS = `${HEADER}
${COMMON_MATH}
${PARTICLE_RATE_GLSL}
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uPosTex;
uniform sampler2D uVelTex;
uniform sampler2D uHomePos;
uniform int uTexSize;
uniform float uDt;
uniform float uLifeRate;
uniform float uReset;

void main() {
  int sz = max(uTexSize, 1);
  ivec2 iuv = clamp(ivec2(gl_FragCoord.xy), ivec2(0), ivec2(sz - 1));
  vec2 uv = (vec2(iuv) + 0.5) / float(sz);

  vec4 home = texelFetch(uHomePos, iuv, 0);
  bool homeValid = home.w >= 0.5;
  if (uReset > 0.5) {
    // Staggered negative pre-birth life so a newly seeded field emits smoothly
    // over one lifetime instead of popping in all at once.
    fragColor = homeValid ? vec4(home.xyz, -hash21(uv)) : vec4(0.0, 0.0, 0.0, -1.0);
    return;
  }

  vec4 posLife = texelFetch(uPosTex, iuv, 0);
  float life = posLife.w;
  if (isnan(life) || isinf(life)) life = -1.0;
  float rate = particleRate(uv, uLifeRate);

  if (life <= 0.0) {
    if (!homeValid) {
      fragColor = vec4(0.0, 0.0, 0.0, -1.0);
      return;
    }
    float nl = life + uDt * rate;
    fragColor = (nl > 0.0) ? vec4(home.xyz, 1.0) : vec4(home.xyz, nl);
    return;
  }

  float aged = life - uDt * rate;
  if (aged <= 0.0) {
    fragColor = homeValid ? vec4(home.xyz, 1.0) : vec4(0.0, 0.0, 0.0, -1.0);
    return;
  }

  vec3 vel = texelFetch(uVelTex, iuv, 0).xyz;
  vec3 nextPos = posLife.xyz + vel * uDt;
  if (any(isnan(nextPos)) || any(isinf(nextPos))) {
    nextPos = homeValid ? home.xyz : vec3(0.0);
  }
  nextPos = clamp(nextPos, vec3(-1000.0), vec3(1000.0));
  fragColor = vec4(nextPos, aged);
}
`;

export const PARTICLE_VELOCITY_FS = `${HEADER}
${COMMON_MATH}
${PARTICLE_RATE_GLSL}
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uPosTex;
uniform sampler2D uVelTex;
uniform sampler2D uHomePos;
uniform int uTexSize;
uniform float uDt;
uniform float uTime;
uniform float uLifeRate;
uniform float uReset;
uniform float uFlow;
uniform float uGravity;
uniform float uSpread;
uniform float uDamping; // already scaled for dt: pow(damping60Hz, dt * 60)
uniform float uReturn;
uniform vec3 uHitOrigin;
uniform float uHitRadius;
uniform float uHitStrength; // one-shot delta-v (m/s), consumed on step()
uniform int uRepelCount;    // 0, 1, or 2
uniform vec3 uRepel0;
uniform vec3 uRepel1;
uniform float uRepelRadius;
uniform float uRepelStrength;

void main() {
  int sz = max(uTexSize, 1);
  ivec2 iuv = clamp(ivec2(gl_FragCoord.xy), ivec2(0), ivec2(sz - 1));
  vec2 uv = (vec2(iuv) + 0.5) / float(sz);
  float seed = hash21(uv + vec2(11.3, 29.7));

  if (uReset > 0.5) {
    fragColor = vec4(0.0, 0.0, 0.0, seed);
    return;
  }

  vec4 posLife = texelFetch(uPosTex, iuv, 0);
  vec4 home = texelFetch(uHomePos, iuv, 0);
  bool homeValid = home.w >= 0.5;
  vec3 pos = posLife.xyz;
  float life = posLife.w;
  if (isnan(life) || isinf(life)) life = -1.0;
  float rate = particleRate(uv, uLifeRate);

  bool born = (life <= 0.0)
    ? (life + uDt * rate > 0.0)
    : (life - uDt * rate <= 0.0);
  if (born) {
    if (!homeValid) {
      fragColor = vec4(0.0, 0.0, 0.0, seed);
      return;
    }
    vec2 tOff = vec2(fract(uTime * 0.317), fract(uTime * 0.731));
    vec3 rnd = vec3(
      hash21(uv + vec2(0.13, 0.19) + tOff),
      hash21(uv + vec2(0.71, 0.43) + tOff),
      hash21(uv + vec2(0.37, 0.89) + tOff)
    ) - 0.5;
    fragColor = vec4(rnd * uSpread, seed);
    return;
  }
  if (life <= 0.0) {
    fragColor = vec4(0.0, 0.0, 0.0, seed);
    return;
  }

  vec3 vel = texelFetch(uVelTex, iuv, 0).xyz;
  if (any(isnan(vel)) || any(isinf(vel))) vel = vec3(0.0);

  // Ambient pseudo-curl flow swirl + gravity.
  if (abs(uFlow) > 1e-6) {
    vec3 flow = vec3(
      sin(pos.y * 3.0 + uTime),
      cos(pos.z * 3.0 + uTime * 1.3),
      sin(pos.x * 3.0 + uTime * 0.7)
    );
    vel += flow * (uFlow * uDt);
  }
  vel.y -= uGravity * uDt;

  // Home-return spring so a dispersed cloud reforms after a repeller moves away.
  if (uReturn > 1e-6 && homeValid) {
    vel += (home.xyz - pos) * (uReturn * uDt);
  }

  // One-shot outward hit impulse (delta-v in m/s).
  if (abs(uHitStrength) > 1e-5 && uHitRadius > 1e-5) {
    vec3 d = pos - uHitOrigin;
    float k = 1.0 - smoothstep(0.0, uHitRadius, length(d));
    vec3 fallbackDir = safeNormalize(
      vec3(seed - 0.5, 0.5, fract(seed * 7.13) - 0.5),
      vec3(0.0, 1.0, 0.0)
    );
    vel += safeNormalize(d, fallbackDir) * (k * uHitStrength);
  }

  // Moving repellers (up to 2 VR hands/controllers in p_cap space).
  if (uRepelCount > 0 && uRepelStrength > 1e-5 && uRepelRadius > 1e-5) {
    vec3 dr0 = pos - uRepel0;
    float kr0 = 1.0 - smoothstep(0.0, uRepelRadius, length(dr0));
    vel += safeNormalize(dr0, vec3(0.0, 1.0, 0.0)) * (kr0 * uRepelStrength * uDt);
    if (uRepelCount > 1) {
      vec3 dr1 = pos - uRepel1;
      float kr1 = 1.0 - smoothstep(0.0, uRepelRadius, length(dr1));
      vel += safeNormalize(dr1, vec3(0.0, 1.0, 0.0)) * (kr1 * uRepelStrength * uDt);
    }
  }

  vel *= uDamping;
  if (any(isnan(vel)) || any(isinf(vel))) vel = vec3(0.0);
  vel = clamp(vel, vec3(-100.0), vec3(100.0));
  fragColor = vec4(vel, seed);
}
`;

export const PARTICLE_COLOR_FS = `${HEADER}
${COMMON_MATH}
${PARTICLE_RATE_GLSL}
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uPosTex;
uniform sampler2D uColTex;
uniform sampler2D uHomeCol; // RGBA8 sRGB; decoded once to linear on latch
uniform int uTexSize;
uniform float uDt;
uniform float uLifeRate;
uniform float uReset;

void main() {
  int sz = max(uTexSize, 1);
  ivec2 iuv = clamp(ivec2(gl_FragCoord.xy), ivec2(0), ivec2(sz - 1));
  vec2 uv = (vec2(iuv) + 0.5) / float(sz);

  if (uReset > 0.5) {
    vec3 homeLin = srgbToLinear(texelFetch(uHomeCol, iuv, 0).rgb);
    fragColor = vec4(homeLin, 1.0);
    return;
  }

  float life = texelFetch(uPosTex, iuv, 0).w;
  if (isnan(life) || isinf(life)) life = -1.0;
  float rate = particleRate(uv, uLifeRate);
  bool born = (life <= 0.0)
    ? (life + uDt * rate > 0.0)
    : (life - uDt * rate <= 0.0);

  if (born || life <= 0.0) {
    vec3 homeLin = srgbToLinear(texelFetch(uHomeCol, iuv, 0).rgb);
    fragColor = vec4(homeLin, 1.0);
    return;
  }

  vec3 prevLin = sanitizeHdr(texelFetch(uColTex, iuv, 0).rgb);
  fragColor = vec4(prevLin, 1.0);
}
`;

export const PARTICLE_RENDER_VS = `${HEADER}
${COMMON_MATH}

uniform sampler2D uPosTex;
uniform sampler2D uColTex;
uniform int uTexSize;
uniform mat4 uCaptureMat;
uniform mat4 uViewProj;
uniform float uSize;
uniform float uProjScale;
uniform float uDpr;
uniform float uMaxPointSize;

out float vLife;
out vec3 vColor;
out vec3 vWorldPos;

void main() {
  int sz = max(uTexSize, 1);
  int rank = gl_VertexID;
  int ix = rank % sz;
  int iy = rank / sz;
  ivec2 iuv = clamp(ivec2(ix, iy), ivec2(0), ivec2(sz - 1));

  vec4 posLife = texelFetch(uPosTex, iuv, 0);
  float life = posLife.w;
  if (life <= 0.001 || isnan(life) || isinf(life)) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    vLife = 0.0;
    vColor = vec3(0.0);
    vWorldPos = vec3(0.0);
    return;
  }

  vec4 wp = uCaptureMat * vec4(posLife.xyz, 1.0);
  vec4 clip = uViewProj * wp;
  if (clip.w <= 0.03) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    vLife = 0.0;
    vColor = vec3(0.0);
    vWorldPos = vec3(0.0);
    return;
  }

  gl_Position = clip;
  vLife = clamp(life, 0.0, 1.0);
  vColor = sanitizeHdr(texelFetch(uColTex, iuv, 0).rgb);
  vWorldPos = wp.xyz;

  // 0.30 * uProjScale matches ~/crypt's 300 / -mv.z scale at ~1000 px projScale
  // while scaling accurately with viewport size, DPR, and WebXR asymmetric FOV.
  float px = (uSize * 0.30) * (uProjScale / max(clip.w, 0.12)) * clamp(vLife, 0.2, 1.0);
  float minPx = max(uDpr, 1.0);
  gl_PointSize = clamp(px, minPx, max(uMaxPointSize, minPx));
}
`;

export const PARTICLE_RENDER_FS = `${HEADER}
${COMMON_MATH}
${LIGHTING_GLSL}
${DIRECT_OUT_GLSL}

in float vLife;
in vec3 vColor; // linear RGB latched at birth
in vec3 vWorldPos;
out vec4 fragColor;

uniform vec3 uTintLinear;
uniform float uColorFromCloud;
uniform float uParticleLighting;
uniform float uLightStrength;
uniform int uBlendMode; // 0 = additive, 1 = normal, 2 = multiply
uniform mat3 uInvViewRot;

void main() {
  vec2 c = gl_PointCoord - 0.5;
  float r2 = dot(c, c);
  if (r2 > 0.25) discard;
  float r = sqrt(max(r2, 0.0));
  float a = sanitizeScalar((1.0 - smoothstep(0.0, 0.5, r)) * clamp(vLife, 0.0, 1.0), 1.0);
  if (a <= 0.0005) discard;

  vec3 col = mix(uTintLinear, vColor, clamp(uColorFromCloud, 0.0, 1.0));

  if (uParticleLighting > 0.5) {
    // View-space hemisphere impostor normal rotated into world space (stereo-consistent).
    vec3 nView = vec3(2.0 * c.x, -2.0 * c.y, sqrt(max(0.0, 1.0 - 4.0 * r2)));
    vec3 nWorld = safeNormalize(uInvViewRot * nView, vec3(0.0, 1.0, 0.0));
    float ndotl = clamp(nView.z, 0.0, 1.0);
    float base = mix(1.0, uAmbient + uBaseLight * ndotl, clamp(uShaded, 0.0, 1.0));
    float gain = uRoomBrightness * base * evalRoomFactor()
               + evalSpotAndFlash(vWorldPos, nWorld) * max(uLightStrength, 0.0);
    col *= gain;
  }

  if (uBlendMode == 2) {
    // Multiply (DST_COLOR, ZERO): white identity at transparent sprite edges.
    vec3 mCol = clamp(encodeSceneColor(col), vec3(0.0), vec3(1.0));
    fragColor = vec4(mix(vec3(1.0), mCol, a), 1.0);
  } else if (uBlendMode == 1) {
    // Normal alpha-over (SRC_ALPHA, ONE_MINUS_SRC_ALPHA).
    fragColor = vec4(encodeSceneColor(col), a);
  } else {
    // Additive (ONE, ONE).
    fragColor = vec4(encodeAdditiveColor(col * a), a);
  }
}
`;

/** Deterministic 32-bit integer hash (Murmur3 finalizer) for non-shimmering tail slots. */
function hashU32(x) {
  let h = (x ^ 0x9e3779b9) >>> 0;
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b) >>> 0;
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35) >>> 0;
  return (h ^ (h >>> 16)) >>> 0;
}

/**
 * Populate GPU home-position (RGBA32F: xyz + valid) and home-color (RGBA8 sRGB) buffers
 * from a source point cloud.
 *
 * The active prefix [0, activeCount) uses deterministic stratified sampling
 * floor((i + 0.5) * count / activeCount), which is the exact identity map when
 * density === 1.0 and count <= capacity. Remaining slots [activeCount, capacity)
 * are deterministically hash-sampled so raising density mid-run reveals valid,
 * non-shimmering particles immediately.
 */
export function sampleStratifiedHomes(
  positions,
  rgb,
  count,
  capacity,
  density = 1.0,
  tintSrgb = [1, 1, 1],
  outPos = null,
  outCol = null
) {
  const cap = Number.isFinite(capacity) && capacity > 0 ? Math.trunc(capacity) : 0;
  const homePos = (outPos && outPos.length === cap * 4) ? outPos : new Float32Array(cap * 4);
  const homeCol = (outCol && outCol.length === cap * 4) ? outCol : new Uint8Array(cap * 4);

  const maxFromBuf = positions && positions.length ? Math.floor(positions.length / 3) : 0;
  const srcCount = (Number.isFinite(count) && count > 0)
    ? Math.min(Math.trunc(count), maxFromBuf)
    : 0;

  if (cap === 0 || srcCount === 0) {
    homePos.fill(0);
    homeCol.fill(0);
    return { homePos, homeCol, activeCount: 0, sourceCount: 0 };
  }

  const d = Number.isFinite(density) ? clamp(density, 0, MAX_DENSITY) : 1.0;
  const activeCount = Math.min(cap, Math.round(d * srcCount));
  const hasRgb = Boolean(rgb) && rgb.length >= srcCount * 3;
  const t = tintSrgb || [1, 1, 1];
  const tr = Math.round(clamp(Number.isFinite(t[0]) ? t[0] : 1, 0, 1) * 255);
  const tg = Math.round(clamp(Number.isFinite(t[1]) ? t[1] : 1, 0, 1) * 255);
  const tb = Math.round(clamp(Number.isFinite(t[2]) ? t[2] : 1, 0, 1) * 255);
  const isIdentity = activeCount === srcCount;
  const invU32 = 1 / 4294967296;

  for (let i = 0; i < cap; i++) {
    let s;
    if (i < activeCount) {
      s = isIdentity ? i : Math.min(srcCount - 1, Math.floor(((i + 0.5) * srcCount) / activeCount));
    } else {
      s = Math.min(srcCount - 1, Math.floor(hashU32(i) * invU32 * srcCount));
    }
    const s3 = s * 3;
    const o = i * 4;
    const px = positions[s3];
    const py = positions[s3 + 1];
    const pz = positions[s3 + 2];
    if (Number.isFinite(px) && Number.isFinite(py) && Number.isFinite(pz)) {
      homePos[o] = px;
      homePos[o + 1] = py;
      homePos[o + 2] = pz;
      homePos[o + 3] = 1.0;
    } else {
      homePos[o] = 0.0;
      homePos[o + 1] = 0.0;
      homePos[o + 2] = 0.0;
      homePos[o + 3] = 0.0;
    }

    if (hasRgb) {
      homeCol[o] = rgb[s3];
      homeCol[o + 1] = rgb[s3 + 1];
      homeCol[o + 2] = rgb[s3 + 2];
    } else {
      homeCol[o] = tr;
      homeCol[o + 1] = tg;
      homeCol[o + 2] = tb;
    }
    homeCol[o + 3] = 255;
  }

  return { homePos, homeCol, activeCount, sourceCount: srcCount };
}

function set1f(gl, loc, v) { if (loc != null) gl.uniform1f(loc, v); }
function set1i(gl, loc, v) { if (loc != null) gl.uniform1i(loc, v); }
function set3f(gl, loc, x, y, z) { if (loc != null) gl.uniform3f(loc, x, y, z); }
function setMat3(gl, loc, m) { if (loc != null) gl.uniformMatrix3fv(loc, false, m); }
function setMat4(gl, loc, m) { if (loc != null) gl.uniformMatrix4fv(loc, false, m); }

function applyOptionPatch(target, partial) {
  if (!partial || typeof partial !== 'object') return;
  const num = (key, lo, hi) => {
    const v = partial[key];
    if (typeof v === 'number' && Number.isFinite(v)) {
      target[key] = clamp(v, lo, hi);
    }
  };
  if (partial.enabled !== undefined) target.enabled = Boolean(partial.enabled);
  num('density', MIN_DENSITY, MAX_DENSITY);
  num('size', 0.001, 10.0);
  num('lifetime', 0.05, 60.0);
  num('gravity', -3.0, 3.0);
  num('spread', 0.0, 10.0);
  num('flow', 0.0, 10.0);
  num('damping', 0.0, 1.0);
  num('returnHome', 0.0, 50.0);
  if (partial.colorFromCloud !== undefined) target.colorFromCloud = Boolean(partial.colorFromCloud);
  if (partial.tint && partial.tint.length >= 3 && v3IsFinite(partial.tint)) {
    target.tint = [
      clamp(partial.tint[0], 0, 1),
      clamp(partial.tint[1], 0, 1),
      clamp(partial.tint[2], 0, 1),
    ];
  }
  if (partial.lighting !== undefined) target.lighting = Boolean(partial.lighting);
  num('lightStrength', 0.0, 10.0);
  if (typeof partial.blend === 'string' && Object.prototype.hasOwnProperty.call(BLEND_MODE_INDEX, partial.blend)) {
    target.blend = partial.blend;
  }
  num('repelRadius', 0.0, 5.0);
  num('repelStrength', 0.0, 100.0);
}

export class ParticleField {
  constructor(gl, { textureSize = 256, defaults = {} } = {}) {
    this.gl = gl || null;
    this.texSize = clamp(Math.trunc(Number(textureSize) || 256), 1, 2048);
    this.capacity = this.texSize * this.texSize;

    this._opts = {
      ...SUBJECT_PARTICLE_DEFAULTS,
      tint: [...SUBJECT_PARTICLE_DEFAULTS.tint],
    };
    applyOptionPatch(this._opts, defaults);
    this._tintLinear = srgbToLin3(this._opts.tint);

    this._supported = false;
    this._seeded = false;
    this._hasStepped = false;
    this._pendingReset = false;
    this._sourceCount = 0;
    this._activeCount = 0;
    this._simTime = 0;

    this._hitOrigin = [0, 0, 0];
    this._hitStrength = 0;
    this._hitRadius = 1.5;

    this._repelCount = 0;
    this._repel0 = [0, 0, 0];
    this._repel1 = [0, 0, 0];

    this._invViewRot = new Float32Array(9);
    this._maxPointSize = 64;

    this._posFbo = null;
    this._velFbo = null;
    this._colFbo = null;
    this._homePosTex = null;
    this._homeColTex = null;
    this._homeFbo = null;
    this._homeFboChecked = false;
    this._homePosBuf = null;
    this._homeColBuf = null;
    this._vao = null;
    this._posProg = null;
    this._velProg = null;
    this._colProg = null;
    this._renderProg = null;

    if (this.gl) {
      this._initGpu();
    }
  }

  _initGpu() {
    const gl = this.gl;
    const S = this.texSize;
    let fmt = detectFloatRenderFormat(gl);
    if (!fmt) return;

    const halfFmt = {
      internalFormat: gl.RGBA16F,
      format: gl.RGBA,
      type: gl.HALF_FLOAT,
      isHalf: true,
    };

    try {
      let posFbo = createPingPongFbo(gl, S, S, null, fmt);
      if (!posFbo && !fmt.isHalf) {
        // Fallback if RGBA32F FBO is incomplete despite EXT_color_buffer_float.
        fmt = halfFmt;
        posFbo = createPingPongFbo(gl, S, S, null, fmt);
      }
      if (!posFbo) return;
      this._posFbo = posFbo;

      this._velFbo = createPingPongFbo(gl, S, S, null, fmt);
      if (!this._velFbo) {
        this.dispose();
        return;
      }

      // Linear RGB latched at birth fits comfortably in RGBA16F; fall back to fmt if needed.
      this._colFbo = createPingPongFbo(gl, S, S, null, halfFmt)
        || (fmt.isHalf ? null : createPingPongFbo(gl, S, S, null, fmt));
      if (!this._colFbo) {
        this.dispose();
        return;
      }

      // RGBA32F with NEAREST sampling is core in WebGL2 (no float-render/linear ext required).
      this._homePosTex = createDataTexture(gl, S, S, gl.RGBA32F, gl.RGBA, gl.FLOAT, null);
      this._homeColTex = createDataTexture(gl, S, S, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, null);
      this._vao = createFullscreenVao(gl);

      this._posProg = createProgram(gl, 'particle_pos', FULLSCREEN_VS, PARTICLE_POSITION_FS);
      this._velProg = createProgram(gl, 'particle_vel', FULLSCREEN_VS, PARTICLE_VELOCITY_FS);
      this._colProg = createProgram(gl, 'particle_col', FULLSCREEN_VS, PARTICLE_COLOR_FS);
      this._renderProg = createProgram(gl, 'particle_render', PARTICLE_RENDER_VS, PARTICLE_RENDER_FS);

      const range = gl.getParameter(gl.ALIASED_POINT_SIZE_RANGE);
      if (range && Number.isFinite(range[1]) && range[1] > 0) {
        this._maxPointSize = range[1];
      }
      this._supported = true;
    } catch (err) {
      this.dispose();
      throw err;
    }
  }

  isSupported() {
    return this._supported;
  }

  isSeeded() {
    return this._seeded;
  }

  getActiveCount() {
    return this._activeCount;
  }

  setOptions(partial) {
    applyOptionPatch(this._opts, partial);
    if (partial && partial.tint !== undefined) {
      this._tintLinear = srgbToLin3(this._opts.tint);
    }
    this._activeCount = this._sourceCount > 0
      ? Math.min(this.capacity, Math.round(this._opts.density * this._sourceCount))
      : 0;
  }

  getOptions() {
    return {
      ...this._opts,
      tint: [...this._opts.tint],
    };
  }

  /**
   * Copy all live-tunable settings (including density) from another ParticleField,
   * while preserving this field's own `enabled` flag (matches ~/crypt playback mirror).
   */
  syncSettingsFrom(otherField) {
    if (!otherField || otherField === this || typeof otherField.getOptions !== 'function') return;
    const src = otherField.getOptions();
    delete src.enabled;
    this.setOptions(src);
  }

  /** Update spawn (home) positions and colors without disturbing live particles. */
  setHome(positions, rgb = null, count = undefined) {
    if (!this._supported || !positions) return;
    const n = (count === undefined || count === null) ? Math.floor(positions.length / 3) : count;
    if (!Number.isFinite(n) || n <= 0) return;

    if (!this._homePosBuf) {
      this._homePosBuf = new Float32Array(this.capacity * 4);
      this._homeColBuf = new Uint8Array(this.capacity * 4);
    }

    const res = sampleStratifiedHomes(
      positions,
      rgb,
      n,
      this.capacity,
      this._opts.density,
      this._opts.tint,
      this._homePosBuf,
      this._homeColBuf
    );
    if (res.sourceCount <= 0) return;

    this._sourceCount = res.sourceCount;
    this._activeCount = res.activeCount;

    const gl = this.gl;
    const S = this.texSize;
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);

    gl.bindTexture(gl.TEXTURE_2D, this._homePosTex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, S, S, gl.RGBA, gl.FLOAT, this._homePosBuf);

    gl.bindTexture(gl.TEXTURE_2D, this._homeColTex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, S, S, gl.RGBA, gl.UNSIGNED_BYTE, this._homeColBuf);

    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  /** Update home textures and schedule a one-shot staggered reset of all particles. */
  seedFrom(positions, rgb = null, count = undefined) {
    if (!this._supported || !positions) return;
    const n = (count === undefined || count === null) ? Math.floor(positions.length / 3) : count;
    if (!Number.isFinite(n) || n <= 0 || positions.length < 3) return;
    this.setHome(positions, rgb, n);
    if (this._sourceCount > 0) {
      this._seeded = true;
      this._pendingReset = true;
      this._hasStepped = false;
    }
  }

  /**
   * Lazily create an MRT FBO attaching `_homePosTex` (COLOR_ATTACHMENT0) and
   * `_homeColTex` (COLOR_ATTACHMENT1) so GPU depth-texture streams can scatter
   * particle homes directly on GPU without CPU `sampleWorldPoints` allocations.
   */
  ensureHomeFbo() {
    if (!this._supported || !this.gl || !this._homePosTex || !this._homeColTex) return null;
    if (this._homeFbo) {
      return { fbo: this._homeFbo, texSize: this.texSize, capacity: this.capacity };
    }
    if (this._homeFboChecked) return null;
    this._homeFboChecked = true;
    const gl = this.gl;
    if (typeof gl.drawBuffers !== 'function' || gl.COLOR_ATTACHMENT1 === undefined) return null;
    const prevFbo = gl.getParameter(gl.FRAMEBUFFER_BINDING);
    const fbo = gl.createFramebuffer();
    try {
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this._homePosTex, 0);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, this._homeColTex, 0);
      const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
      if (!ok) {
        gl.deleteFramebuffer(fbo);
        return null;
      }
      this._homeFbo = fbo;
      return { fbo, texSize: this.texSize, capacity: this.capacity };
    } finally {
      gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo);
    }
  }

  /** Record updated home count after a direct GPU scatter pass into `_homeFbo`. */
  markHomeUpdatedFromGpu(sourceCount, reset = false) {
    if (!this._supported || !(sourceCount > 0)) return;
    this._sourceCount = sourceCount | 0;
    this._activeCount = Math.min(this.capacity, Math.round(this._opts.density * this._sourceCount));
    if (reset || !this._seeded) {
      this._seeded = true;
      this._pendingReset = true;
      this._hasStepped = false;
    }
  }

  /** Queue a one-shot outward velocity impulse (m/s) in p_cap space, consumed on next step(). */
  hit(origin, strength = 1.0, radius = 1.5) {
    if (!v3IsFinite(origin)) return;
    if (!Number.isFinite(strength) || !Number.isFinite(radius) || radius <= 0) return;
    this._hitOrigin[0] = origin[0];
    this._hitOrigin[1] = origin[1];
    this._hitOrigin[2] = origin[2];
    this._hitStrength = strength;
    this._hitRadius = radius;
  }

  /** Set up to 2 moving repeller sphere centers ([x, y, z] in p_cap space). */
  setRepellers(points) {
    let n = 0;
    if (Array.isArray(points)) {
      for (let i = 0; i < points.length && n < 2; i++) {
        const p = points[i];
        if (!v3IsFinite(p)) continue;
        const dst = n === 0 ? this._repel0 : this._repel1;
        dst[0] = p[0];
        dst[1] = p[1];
        dst[2] = p[2];
        n++;
      }
    }
    this._repelCount = n;
  }

  /** Clear seeded state so step() and render() become no-ops until the next seedFrom(). */
  clear() {
    this._seeded = false;
    this._hasStepped = false;
    this._pendingReset = false;
    this._sourceCount = 0;
    this._activeCount = 0;
    this._hitStrength = 0;
  }

  /** Advance the GPU simulation once per frame (call BEFORE the WebXR stereo eye loop). */
  step(dt, time = undefined) {
    if (!this._supported || !this._opts.enabled || !this._seeded) return;

    const safeDt = Number.isFinite(dt) ? clamp(dt, 0, MAX_DT) : 0;
    const resetFlag = this._pendingReset ? 1.0 : 0.0;
    if (safeDt === 0 && resetFlag === 0 && this._hitStrength === 0) return;

    if (Number.isFinite(time)) {
      this._simTime = time;
    } else {
      this._simTime += safeDt;
    }

    const gl = this.gl;
    const S = this.texSize;
    const opts = this._opts;
    const lifeRate = 1.0 / Math.max(opts.lifetime, 0.05);
    const damp = Math.pow(clamp(opts.damping, 0.0, 1.0), safeDt * 60.0);

    // All three passes read the previous step's .read textures so they agree on rebirth.
    const posRead = this._posFbo.read.tex;
    const velRead = this._velFbo.read.tex;
    const colRead = this._colFbo.read.tex;

    withOffscreenPass(gl, this._posFbo.write.fbo, S, S, () => {
      gl.bindVertexArray(this._vao);

      // 1. Position + life pass.
      {
        const u = this._posProg.u;
        gl.useProgram(this._posProg.prog);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, posRead);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, velRead);
        gl.activeTexture(gl.TEXTURE2);
        gl.bindTexture(gl.TEXTURE_2D, this._homePosTex);
        set1i(gl, u.uPosTex, 0);
        set1i(gl, u.uVelTex, 1);
        set1i(gl, u.uHomePos, 2);
        set1i(gl, u.uTexSize, S);
        set1f(gl, u.uDt, safeDt);
        set1f(gl, u.uLifeRate, lifeRate);
        set1f(gl, u.uReset, resetFlag);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      }

      // 2. Velocity pass (same texture units 0=pos, 1=vel, 2=homePos).
      {
        const u = this._velProg.u;
        gl.bindFramebuffer(gl.FRAMEBUFFER, this._velFbo.write.fbo);
        gl.useProgram(this._velProg.prog);
        set1i(gl, u.uPosTex, 0);
        set1i(gl, u.uVelTex, 1);
        set1i(gl, u.uHomePos, 2);
        set1i(gl, u.uTexSize, S);
        set1f(gl, u.uDt, safeDt);
        set1f(gl, u.uTime, this._simTime);
        set1f(gl, u.uLifeRate, lifeRate);
        set1f(gl, u.uReset, resetFlag);
        set1f(gl, u.uFlow, opts.flow);
        set1f(gl, u.uGravity, opts.gravity);
        set1f(gl, u.uSpread, opts.spread);
        set1f(gl, u.uDamping, damp);
        set1f(gl, u.uReturn, opts.returnHome);
        set3f(gl, u.uHitOrigin, this._hitOrigin[0], this._hitOrigin[1], this._hitOrigin[2]);
        set1f(gl, u.uHitRadius, this._hitRadius);
        set1f(gl, u.uHitStrength, this._hitStrength);
        set1i(gl, u.uRepelCount, this._repelCount);
        set3f(gl, u.uRepel0, this._repel0[0], this._repel0[1], this._repel0[2]);
        set3f(gl, u.uRepel1, this._repel1[0], this._repel1[1], this._repel1[2]);
        set1f(gl, u.uRepelRadius, opts.repelRadius);
        set1f(gl, u.uRepelStrength, this._repelCount > 0 ? opts.repelStrength : 0.0);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      }

      // 3. Birth-latched linear color pass (unit 0=pos, 1=col, 2=homeCol).
      {
        const u = this._colProg.u;
        gl.bindFramebuffer(gl.FRAMEBUFFER, this._colFbo.write.fbo);
        gl.useProgram(this._colProg.prog);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, colRead);
        gl.activeTexture(gl.TEXTURE2);
        gl.bindTexture(gl.TEXTURE_2D, this._homeColTex);
        set1i(gl, u.uPosTex, 0);
        set1i(gl, u.uColTex, 1);
        set1i(gl, u.uHomeCol, 2);
        set1i(gl, u.uTexSize, S);
        set1f(gl, u.uDt, safeDt);
        set1f(gl, u.uLifeRate, lifeRate);
        set1f(gl, u.uReset, resetFlag);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      }

      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, null);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, null);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, null);
      gl.bindVertexArray(null);
    });

    this._posFbo.swap();
    this._velFbo.swap();
    this._colFbo.swap();
    this._pendingReset = false;
    this._hitStrength = 0;
    this._hasStepped = true;
  }

  /** Render the active particle prefix using a shared RenderContext. */
  render(ctx) {
    if (!this._supported || !this._opts.enabled || !this._seeded || !this._hasStepped || !ctx) {
      return;
    }
    const active = this._activeCount;
    if (active <= 0) return;

    const gl = this.gl;
    const opts = this._opts;
    const u = this._renderProg.u;

    try {
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.depthMask(false);
      gl.enable(gl.BLEND);
      gl.blendEquation(gl.FUNC_ADD);

      const blendIdx = BLEND_MODE_INDEX[opts.blend] ?? 0;
      if (blendIdx === 2) {
        gl.blendFuncSeparate(gl.DST_COLOR, gl.ZERO, gl.ZERO, gl.ONE);
      } else if (blendIdx === 1) {
        gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      } else {
        gl.blendFuncSeparate(gl.ONE, gl.ONE, gl.ZERO, gl.ONE);
      }

      // Transpose of upper-left 3x3 of orthonormal view matrix (eye -> world rotation).
      const v = ctx.view;
      const inv = this._invViewRot;
      if (v && v.length >= 11) {
        inv[0] = v[0]; inv[1] = v[4]; inv[2] = v[8];
        inv[3] = v[1]; inv[4] = v[5]; inv[5] = v[9];
        inv[6] = v[2]; inv[7] = v[6]; inv[8] = v[10];
      } else {
        inv[0] = 1; inv[1] = 0; inv[2] = 0;
        inv[3] = 0; inv[4] = 1; inv[5] = 0;
        inv[6] = 0; inv[7] = 0; inv[8] = 1;
      }

      const dpr = Number.isFinite(ctx.dpr) && ctx.dpr > 0 ? ctx.dpr : 1;
      const projScale = Number.isFinite(ctx.projScale)
        ? ctx.projScale
        : (ctx.viewportH || 720) * 0.5 * (ctx.proj ? ctx.proj[5] : 1.0);

      gl.useProgram(this._renderProg.prog);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this._posFbo.read.tex);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this._colFbo.read.tex);
      set1i(gl, u.uPosTex, 0);
      set1i(gl, u.uColTex, 1);
      set1i(gl, u.uTexSize, this.texSize);
      setMat4(gl, u.uCaptureMat, ctx.captureMat || IDENTITY_M4);
      setMat4(gl, u.uViewProj, ctx.viewProj || IDENTITY_M4);
      set1f(gl, u.uSize, opts.size);
      set1f(gl, u.uProjScale, projScale);
      set1f(gl, u.uDpr, dpr);
      set1f(gl, u.uMaxPointSize, Math.min(this._maxPointSize, 64 * dpr));
      set3f(gl, u.uTintLinear, this._tintLinear[0], this._tintLinear[1], this._tintLinear[2]);
      set1f(gl, u.uColorFromCloud, opts.colorFromCloud ? 1.0 : 0.0);
      set1f(gl, u.uParticleLighting, opts.lighting ? 1.0 : 0.0);
      set1f(gl, u.uLightStrength, opts.lightStrength);
      set1i(gl, u.uBlendMode, blendIdx);
      setMat3(gl, u.uInvViewRot, inv);

      bindLightingUniforms(gl, u, ctx.lighting);
      bindDirectOutputUniforms(gl, u, Boolean(ctx.directOutput), ctx.exposure ?? 1.0);

      gl.bindVertexArray(this._vao);
      gl.drawArrays(gl.POINTS, 0, active);
      gl.bindVertexArray(null);

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, null);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, null);
    } finally {
      restoreDefaultDrawState(gl);
    }
  }

  dispose() {
    const gl = this.gl;
    if (this._posFbo) { this._posFbo.dispose(); this._posFbo = null; }
    if (this._velFbo) { this._velFbo.dispose(); this._velFbo = null; }
    if (this._colFbo) { this._colFbo.dispose(); this._colFbo = null; }
    if (gl) {
      if (this._homeFbo) { gl.deleteFramebuffer(this._homeFbo); this._homeFbo = null; }
      if (this._homePosTex) { gl.deleteTexture(this._homePosTex); this._homePosTex = null; }
      if (this._homeColTex) { gl.deleteTexture(this._homeColTex); this._homeColTex = null; }
      if (this._vao) { gl.deleteVertexArray(this._vao); this._vao = null; }
      for (const key of ['_posProg', '_velProg', '_colProg', '_renderProg']) {
        if (this[key] && this[key].prog) {
          gl.deleteProgram(this[key].prog);
        }
        this[key] = null;
      }
    }
    this._homePosBuf = null;
    this._homeColBuf = null;
    this._supported = false;
    this._seeded = false;
    this._hasStepped = false;
    this._pendingReset = false;
    this._sourceCount = 0;
    this._activeCount = 0;
    this._hitStrength = 0;
  }
}
