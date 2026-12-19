// Shared GLSL ES 3.00 snippets and uniform binders for the Crypt WebGL2 HDR engine.
// Invariants across every shader:
// - Explicit highp float, int, and sampler2D in both VS and FS.
// - No fixed-size array function parameters (avoids mobile/Pixel Fold driver bugs).
// - Guarded safeNormalize, clamped dot/pow inputs, and isnan/isinf HDR sanitization.
// - Consistent linear HDR: sRGB inputs (vertex RGB AND JPEG textures) decode once via
//   srgbToLinear(); desktop renders into RGBA16F -> bloom -> AgX composite; WebXR direct
//   mode (uDirectOutput > 0.5) applies AgX + linearToSrgb in-shader without an extra FBO.

import { MAX_SHADER_SENSORS } from './palette.js';

export { MAX_SHADER_SENSORS };

export const COLOR_MODE_MAP = {
  sensor: 0,
  hologram: 1,
  rgb: 2,
  depth: 3,
  ir: 4,
};

export const HEADER = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
`;

export const FULLSCREEN_VS = `${HEADER}
out vec2 vUv;
void main() {
  vec2 pos = vec2(
    (gl_VertexID == 1) ? 3.0 : -1.0,
    (gl_VertexID == 2) ? 3.0 : -1.0
  );
  vUv = pos * 0.5 + 0.5;
  gl_Position = vec4(pos, 0.0, 1.0);
}
`;

export const COMMON_MATH = `
vec3 safeNormalize(vec3 v, vec3 fallback) {
  float l2 = dot(v, v);
  return (l2 > 1e-10) ? (v * inversesqrt(l2)) : fallback;
}

vec3 sanitizeHdr(vec3 c) {
  bvec3 bad = bvec3(
    isnan(c.r) || isinf(c.r),
    isnan(c.g) || isinf(c.g),
    isnan(c.b) || isinf(c.b)
  );
  c = mix(c, vec3(0.0), bad);
  return clamp(c, vec3(0.0), vec3(24.0));
}

float sanitizeScalar(float x, float maxVal) {
  if (isnan(x) || isinf(x)) return 0.0;
  return clamp(x, 0.0, maxVal);
}

vec3 srgbToLinear(vec3 c) {
  c = clamp(c, vec3(0.0), vec3(1.0));
  vec3 lo = c / 12.92;
  vec3 hi = pow(max((c + 0.055) / 1.055, vec3(1e-6)), vec3(2.4));
  return mix(lo, hi, step(vec3(0.04045), c));
}

vec3 linearToSrgb(vec3 c) {
  c = clamp(c, vec3(0.0), vec3(1.0));
  vec3 lo = c * 12.92;
  vec3 hi = 1.055 * pow(max(c, vec3(1e-6)), vec3(1.0 / 2.4)) - 0.055;
  return mix(lo, hi, step(vec3(0.0031308), c));
}

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

// Shared architectural cyclorama function so sky and distant floor fog match seamlessly.
vec3 evalCyclorama(vec3 dir, vec3 camPos, vec3 stageTint) {
  vec3 zenith = vec3(0.0054, 0.0065, 0.0086);
  vec3 horizon = vec3(0.0096, 0.0122, 0.0162);
  vec3 nadir = vec3(0.0060, 0.0072, 0.0094);

  float upT = clamp(dir.y, 0.0, 1.0);
  float dnT = clamp(-dir.y, 0.0, 1.0);
  vec3 col = (dir.y >= 0.0)
    ? mix(horizon, zenith, pow(max(upT, 1e-6), 0.46))
    : mix(horizon, nadir, pow(max(dnT, 1e-6), 0.55));

  vec3 toStage = safeNormalize(vec3(0.0, 0.9, 0.0) - camPos, vec3(0.0, 0.0, -1.0));
  float stageAlign = clamp(dot(dir, toStage), 0.0, 1.0);
  float horizBand = exp(-dir.y * dir.y * 24.0);
  float backdropGlow = pow(max(stageAlign, 1e-6), 3.6) * (0.28 + 0.72 * horizBand);
  col += vec3(0.0038, 0.0050, 0.0068) * backdropGlow;
  col += stageTint * (0.0018 * backdropGlow);

  float dome = pow(max(upT, 1e-6), 6.0);
  col += vec3(0.0016, 0.0020, 0.0026) * dome;
  return col;
}
`;

export const AGX_GLSL = `
const mat3 AGX_INSET = mat3(
  0.84247906, 0.04232824, 0.04237565,
  0.07843360, 0.87846864, 0.07843360,
  0.07922375, 0.07916613, 0.87914297
);

const mat3 AGX_OUTSET = mat3(
   1.19687901, -0.05289685, -0.05297164,
  -0.09802088,  1.15190313, -0.09804345,
  -0.09902974, -0.09896118,  1.15107367
);

vec3 agxContrastApprox(vec3 x) {
  vec3 x2 = x * x;
  vec3 x4 = x2 * x2;
  return 15.5 * x4 * x2
       - 40.14 * x4 * x
       + 31.96 * x4
       - 6.868 * x2 * x
       + 0.4298 * x2
       + 0.1191 * x
       - 0.00232;
}

vec3 agxToneMap(vec3 color) {
  const float minEv = -12.47393;
  const float maxEv = 4.026069;
  vec3 c = AGX_INSET * max(color, vec3(0.0));
  c = clamp((log2(max(c, vec3(1e-10))) - minEv) / (maxEv - minEv), vec3(0.0), vec3(1.0));
  c = max(agxContrastApprox(c), vec3(0.0));
  c = pow(max(c, vec3(1e-6)), vec3(1.08));
  float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
  c = max(vec3(l) + 1.34 * (c - vec3(l)), vec3(0.0));
  c = max(AGX_OUTSET * c, vec3(0.0));
  return pow(max(c, vec3(1e-6)), vec3(2.2));
}
`;

// Include in scene fragment shaders so desktop writes linear HDR and WebXR writes
// tone-mapped sRGB directly into the XRWebGLLayer framebuffer.
export const DIRECT_OUT_GLSL = `
${AGX_GLSL}
uniform float uDirectOutput;
uniform float uDirectExposure;

vec3 encodeSceneColor(vec3 linHdr) {
  vec3 c = sanitizeHdr(linHdr);
  if (uDirectOutput < 0.5) return c;
  return linearToSrgb(agxToneMap(c * max(uDirectExposure, 0.05)));
}

vec3 encodeAdditiveColor(vec3 linHdr) {
  vec3 c = sanitizeHdr(linHdr);
  if (uDirectOutput < 0.5) return c;
  vec3 e = c * max(uDirectExposure, 0.05);
  vec3 mapped = e / (vec3(1.0) + e);
  return clamp(pow(max(mapped, vec3(0.0)), vec3(0.75)), vec3(0.0), vec3(1.0));
}
`;

export const COLOR_MODE_GLSL = `
vec3 depthRampLinear(float t) {
  t = clamp(t, 0.0, 1.0);
  vec3 c0 = vec3(1.00, 0.48, 0.28);
  vec3 c1 = vec3(1.00, 0.82, 0.36);
  vec3 c2 = vec3(0.26, 0.90, 0.65);
  vec3 c3 = vec3(0.22, 0.66, 1.00);
  vec3 c4 = vec3(0.14, 0.30, 0.78);
  vec3 s;
  if (t < 0.25) s = mix(c0, c1, t / 0.25);
  else if (t < 0.52) s = mix(c1, c2, (t - 0.25) / 0.27);
  else if (t < 0.78) s = mix(c2, c3, (t - 0.52) / 0.26);
  else s = mix(c3, c4, (t - 0.78) / 0.22);
  return srgbToLinear(s);
}
`;

// Shared world-space lighting (ambient/base, desktop cursor spotlight, VR flashlight).
// World-space math keeps the cone identical in both WebXR eyes (no IPD split).
export const LIGHTING_GLSL = `
uniform float uShaded;        // 1 = apply directional/impostor shading, 0 = flat photo albedo
uniform float uAmbient;       // default 0.45
uniform float uBaseLight;     // default 0.55
uniform float uRoomBrightness;// default 1.0 (overall albedo multiplier, keeps photo RGB crisp)
uniform float uSpotOn;        // desktop cursor spotlight (0/1)
uniform vec3 uSpotPos;        // world-space ray origin (camera eye)
uniform vec3 uSpotDir;        // world-space normalized ray direction through cursor
uniform float uSpotCosInner;
uniform float uSpotCosOuter;
uniform float uSpotIntensity;
uniform float uSpotRoom;      // room multiplier while cursor spotlight is on (default 0.30)
uniform float uFlashOn;       // VR right-controller flashlight (0/1)
uniform vec3 uFlashPos;
uniform vec3 uFlashDir;
uniform float uFlashCosInner;
uniform float uFlashCosOuter;
uniform float uFlashIntensity;
uniform float uFlashRange;
uniform float uFlashRoom;     // room multiplier while flashlight is on (default 0.06)

float evalRoomFactor() {
  float f = mix(1.0, uFlashRoom, clamp(uFlashOn, 0.0, 1.0));
  f *= mix(1.0, uSpotRoom, clamp(uSpotOn, 0.0, 1.0));
  return f;
}

float evalConeLight(vec3 wp, vec3 wn, vec3 pos, vec3 dir, float cosIn, float cosOut, float intensity, float rangeM) {
  vec3 toFrag = wp - pos;
  float dist = length(toFrag);
  vec3 Ld = toFrag / max(dist, 1e-5);
  float cone = smoothstep(cosOut, cosIn, dot(Ld, dir));
  if (cone <= 0.0) return 0.0;
  float atten = (rangeM > 0.0) ? clamp(1.0 - dist / rangeM, 0.0, 1.0) : 1.0;
  atten *= atten;
  vec3 n = safeNormalize(wn, -Ld);
  float diff = max(dot(n, -Ld), 0.0);
  return intensity * cone * atten * (0.35 + 0.65 * diff);
}

float evalSpotAndFlash(vec3 wp, vec3 wn) {
  float add = 0.0;
  if (uFlashOn > 0.001) {
    add += uFlashOn * evalConeLight(wp, wn, uFlashPos, uFlashDir, uFlashCosInner, uFlashCosOuter, uFlashIntensity, uFlashRange);
  }
  if (uSpotOn > 0.001) {
    add += uSpotOn * evalConeLight(wp, wn, uSpotPos, uSpotDir, uSpotCosInner, uSpotCosOuter, uSpotIntensity, 0.0);
  }
  return add;
}

// Apply shared lighting to a linear-space surface albedo.
// ndotl is the view/key shading factor in [0, 1] (used when uShaded > 0.5).
vec3 applyCaptureLighting(vec3 linAlbedo, vec3 wp, vec3 wn, float ndotl) {
  float base = mix(1.0, uAmbient + uBaseLight * clamp(ndotl, 0.0, 1.0), clamp(uShaded, 0.0, 1.0));
  float gain = uRoomBrightness * base * evalRoomFactor() + evalSpotAndFlash(wp, wn);
  return linAlbedo * gain;
}
`;

// Shared GPU xy_table unprojection (supports K4AS demo AND CPV3 with step_u/step_v and
// full-range depth, plus CEXT grid->depth composed into uR_d2w/uT_d2w).
export const UNPROJECT_UNIFORMS = `
uniform sampler2D uXyTable;
uniform ivec2 uTexSize;
uniform vec2 uGridStep;     // (step_u, step_v) full-res px per sub-grid cell; (1,1) default
uniform vec2 uPrincipal;
uniform vec2 uFocal;
uniform float uPinhole;
uniform float uNoiseScale;
uniform vec2 uDepthRangeMm; // (minMm, maxMm); (500,5460) for noisy demo, (1,65535) for live
uniform float uShellSep;
uniform mat3 uR_d2w;        // composed grid-optical -> scene-world rotation
uniform vec3 uT_d2w;        // composed grid-optical -> scene-world translation
uniform vec3 uSensorOrigin; // physical depth-sensor world origin (for beams & shell sep)
uniform float uCamIndex;
uniform float uAssemble;

bool unprojectGridOptical(float u, float v, float cleanMm, float noiseDeltaMm, out vec3 pOpt, out float zMeters) {
  if (cleanMm <= 0.5) {
    pOpt = vec3(0.0);
    zMeters = 0.0;
    return false;
  }
  vec2 fu = vec2(u, v) * max(uGridStep, vec2(1.0));
  ivec2 iuv = clamp(ivec2(int(fu.x + 0.5), int(fu.y + 0.5)), ivec2(0), max(uTexSize - ivec2(1), ivec2(0)));
  vec2 lut = texelFetch(uXyTable, iuv, 0).rg;
  if (isnan(lut.x) || isnan(lut.y) || abs(lut.x) > 1e6 || abs(lut.y) > 1e6) {
    pOpt = vec3(0.0);
    zMeters = 0.0;
    return false;
  }
  vec2 xy = (uPinhole > 0.5) ? ((fu - uPrincipal) / max(uFocal, vec2(1.0))) : lut;
  float zMm = clamp(cleanMm + noiseDeltaMm * uNoiseScale, uDepthRangeMm.x, uDepthRangeMm.y);
  zMeters = zMm * 0.001;
  pOpt = vec3(xy * zMeters, zMeters);
  return true;
}

bool unprojectPoint(float u, float v, float cleanMm, float noiseDeltaMm, out vec3 pWorld, out float zMeters) {
  vec3 pOpt;
  if (!unprojectGridOptical(u, v, cleanMm, noiseDeltaMm, pOpt, zMeters)) {
    pWorld = vec3(0.0);
    return false;
  }
  pWorld = uR_d2w * pOpt + uT_d2w;
  if (uShellSep > 0.0001) {
    vec3 pullDir = safeNormalize(vec3(uSensorOrigin.x, 0.0, uSensorOrigin.z), vec3(0.0, 0.0, 1.0));
    pWorld += pullDir * uShellSep;
  }
  return true;
}

vec3 evalRebeam(float u, float v, float worldY) {
  if (uAssemble >= 0.9999) {
    return vec3(1.0, 1.0, 0.0);
  }
  float h = hash21(vec2(u, v) + vec2(uCamIndex * 37.0, uCamIndex * 19.0));
  float yNorm = clamp(worldY / 1.80, 0.0, 1.0);
  float delay = clamp(uCamIndex * 0.032 + yNorm * 0.34 + h * 0.12, 0.0, 0.50);
  float dur = 0.36;
  float rawT = clamp((uAssemble - delay) / dur, 0.0, 1.0);
  float inv = max(1.0 - rawT, 0.0);
  float localT = 1.0 - inv * inv * inv;
  float dg = (rawT - 0.92) / 0.11;
  float glint = exp(-dg * dg) * (1.0 - smoothstep(0.93, 1.0, uAssemble)) * step(0.05, rawT);
  return vec3(localT, rawT, glint);
}
`;

// Forward Brown-Conrady projection from grid-optical -> depth-optical -> color-camera UV,
// remapped into the subject-cropped JPEG rect (u0, v0, u1, v1).
export const COLOR_UV_GLSL = `
uniform float uHasColorCalib;
uniform mat3 uR_g2c;        // composed grid-optical -> color-optical rotation (R_d2c * R_g2d)
uniform vec3 uT_g2c;        // composed grid-optical -> color-optical translation (m)
uniform vec4 uColorIntr;    // (fx, fy, cx, cy)
uniform vec2 uColorSize;    // (W, H)
uniform vec4 uColorDist0;   // (k1, k2, p1, p2) OpenCV order
uniform vec4 uColorDist1;   // (k3, k4, k5, k6)
uniform vec4 uColorCrop;    // (u0, v0, u1, v1) normalized full-image rect

vec2 projectColorUv(vec3 pGridOpt) {
  vec3 pc = uR_g2c * pGridOpt + uT_g2c;
  float z = (abs(pc.z) > 1e-6) ? pc.z : 1e-6;
  float x = pc.x / z;
  float y = pc.y / z;
  float r2 = x * x + y * y;
  float r4 = r2 * r2;
  float r6 = r4 * r2;
  float num = 1.0 + uColorDist0.x * r2 + uColorDist0.y * r4 + uColorDist1.x * r6;
  float den = 1.0 + uColorDist1.y * r2 + uColorDist1.z * r4 + uColorDist1.w * r6;
  float radial = num / ((abs(den) > 1e-6) ? den : 1.0);
  float p1 = uColorDist0.z;
  float p2 = uColorDist0.w;
  float xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
  float yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
  vec2 uv = (vec2(xd, yd) * uColorIntr.xy + uColorIntr.zw) / max(uColorSize, vec2(1.0));
  uv = clamp(uv, vec2(0.0), vec2(1.0));
  vec2 span = max(uColorCrop.zw - uColorCrop.xy, vec2(1e-6));
  return clamp((uv - uColorCrop.xy) / span, vec2(0.0), vec2(1.0));
}
`;

export const DEFAULT_LIGHTING = {
  shaded: 0,
  ambient: 0.45,
  baseLight: 0.55,
  roomBrightness: 1.0,
  spotOn: 0,
  spotPos: [0, 1.5, 3],
  spotDir: [0, -0.2, -1],
  spotInnerDeg: 10,
  spotOuterDeg: 22,
  spotIntensity: 1.8,
  spotRoom: 0.28,
  flashOn: 0,
  flashPos: [1e6, 1e6, 1e6],
  flashDir: [0, 0, -1],
  flashInnerDeg: 12,
  flashOuterDeg: 20,
  flashIntensity: 2.4,
  flashRange: 4.0,
  flashRoom: 0.06,
};

const DEG2RAD = Math.PI / 180;

export function bindDirectOutputUniforms(gl, u, directOutput = false, exposure = 1.0) {
  if (u.uDirectOutput !== undefined && u.uDirectOutput !== null) {
    gl.uniform1f(u.uDirectOutput, directOutput ? 1.0 : 0.0);
  }
  if (u.uDirectExposure !== undefined && u.uDirectExposure !== null) {
    gl.uniform1f(u.uDirectExposure, exposure);
  }
}

// Radial World Morph shader snippet (5 presets: 0=real, 1=obsidian, 2=blueprint,
// 3=void, 4=mist) expanding smoothly outward from the subject's feet (uMorphOrigin).
export const WORLD_MORPH_GLSL = `
uniform int uMorphPreset;
uniform int uMorphPrevPreset;
uniform float uMorphWaveRadius;
uniform float uMorphWaveWidth;
uniform float uMorphAmount;
uniform vec2 uMorphOrigin;

vec3 evalWorldMorphStyle(int presetId, vec3 baseCol, vec3 wp, vec3 N, vec3 V, float distFromFoot) {
  if (presetId <= 0) return baseCol;
  float luma = dot(baseCol, vec3(0.2126, 0.7152, 0.0722));
  float ndv = clamp(abs(dot(N, V)), 0.0, 1.0);
  float fres = pow(max(1.0 - ndv, 1e-6), 3.0);

  if (presetId == 1) {
    // Obsidian: dark volcanic basalt monolith with cool specular rim.
    vec3 dark = mix(vec3(0.008, 0.011, 0.016), baseCol * 0.16, 0.55);
    float sheen = fres * 0.22 + pow(max(dot(N, safeNormalize(vec3(0.4, 0.85, 0.3), N)), 0.0), 32.0) * 0.18;
    return dark + vec3(0.24, 0.34, 0.48) * sheen;
  }
  if (presetId == 2) {
    // Blueprint: architectural glowing cyan wireframe / metric contour grid.
    // Mask each grid axis by normal alignment so horizontal floors (N.y ~ 1)
    // only draw X/Z blueprint lines rather than flooding on the y == 0 plane.
    vec3 axisMask = 1.0 - smoothstep(vec3(0.25), vec3(0.85), abs(N));

    vec3 gFine = abs(fract(wp * 4.0 - 0.5) - 0.5);
    vec3 fw = max(fwidth(wp * 4.0), vec3(0.015));
    vec3 lFine = (1.0 - smoothstep(vec3(0.0), fw * 1.45, gFine)) * axisMask;
    lFine *= (1.0 - smoothstep(0.28, 0.72, fw));
    float fineGrid = max(lFine.x, max(lFine.y, lFine.z));

    vec3 gMajor = abs(fract(wp - 0.5) - 0.5);
    vec3 fwM = max(fwidth(wp), vec3(0.008));
    vec3 lMajor = (1.0 - smoothstep(vec3(0.0), fwM * 1.65, gMajor)) * axisMask;
    lMajor *= (1.0 - smoothstep(0.32, 0.80, fwM));
    float majorGrid = max(lMajor.x, max(lMajor.y, lMajor.z));

    vec3 navy = vec3(0.008, 0.028, 0.068) + vec3(0.015, 0.055, 0.115) * clamp(luma * 2.2, 0.0, 1.0);
    vec3 cyan = vec3(0.10, 0.74, 1.00);
    return navy + cyan * (fineGrid * 0.28 + majorGrid * 0.78 + fres * 0.35);
  }
  if (presetId == 3) {
    // Void: deep starfield void keeping only floor contact glow around feet.
    float contactGlow = exp(-distFromFoot * distFromFoot / 0.85) * exp(-abs(wp.y) * 3.0);
    float ring = exp(-pow((distFromFoot - 0.72) / 0.06, 2.0)) * exp(-abs(wp.y) * 6.0);
    float starHash = hash21(floor(wp.xz * 12.0 + vec2(wp.y * 7.0)));
    float stars = step(0.992, starHash) * smoothstep(1.2, 4.0, distFromFoot) * 0.45;
    return vec3(0.002, 0.003, 0.006) +
           vec3(0.14, 0.44, 0.72) * (contactGlow * 0.18 + ring * 0.36) +
           vec3(0.75, 0.86, 1.00) * stars;
  }
  // Preset 4: Mist (ethereal atmospheric translucent silver-blue mist).
  float hFade = exp(-max(wp.y, 0.0) * 0.55);
  float distVeil = 1.0 - exp(-distFromFoot * 0.38);
  vec3 mistTone = mix(vec3(0.12, 0.18, 0.26), vec3(0.28, 0.38, 0.50), clamp(luma * 1.4 + fres * 0.4, 0.0, 1.0));
  return mix(baseCol * 0.45, mistTone, clamp(0.45 + 0.45 * distVeil, 0.0, 0.92)) * (0.65 + 0.35 * hFade);
}

vec3 applyWorldMorph(vec3 baseCol, vec3 wp, vec3 N, vec3 V) {
  float amt = clamp(uMorphAmount, 0.0, 1.0);
  if (amt <= 0.001 || (uMorphPreset <= 0 && uMorphPrevPreset <= 0)) {
    return baseCol;
  }
  float dFoot = length(wp.xz - uMorphOrigin);
  float w = max(uMorphWaveWidth, 0.05);
  float inside = 1.0 - smoothstep(uMorphWaveRadius - w, uMorphWaveRadius + w, dFoot);

  vec3 cPrev = evalWorldMorphStyle(uMorphPrevPreset, baseCol, wp, N, V, dFoot);
  vec3 cNext = evalWorldMorphStyle(uMorphPreset, baseCol, wp, N, V, dFoot);
  vec3 morphed = mix(cPrev, cNext, inside);

  // Luminous wavefront pulse ring while the radial transition is sweeping outward.
  float activeWave = step(0.02, uMorphWaveRadius) * (1.0 - smoothstep(12.0, 16.0, uMorphWaveRadius));
  float ring = exp(-pow((dFoot - uMorphWaveRadius) / max(w * 0.38, 0.04), 2.0)) * activeWave;
  vec3 ringCol = (uMorphPreset == 2) ? vec3(0.22, 0.88, 1.0) : vec3(0.45, 0.78, 1.0);
  morphed += ringCol * (ring * 0.42);

  return mix(baseCol, morphed, amt);
}

vec3 evalSkyMorphStyle(int presetId, vec3 baseSky, vec3 dir) {
  if (presetId <= 0) return baseSky;
  if (presetId == 1) return baseSky * vec3(0.45, 0.50, 0.62);
  if (presetId == 2) {
    float elev = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
    return mix(vec3(0.012, 0.042, 0.095), vec3(0.005, 0.018, 0.045), elev);
  }
  if (presetId == 3) {
    vec2 cell = floor(dir.xz / max(abs(dir.y) + 0.35, 0.35) * 42.0);
    float s = step(0.993, hash21(cell)) * smoothstep(0.02, 0.35, dir.y);
    return vec3(0.001, 0.002, 0.004) + vec3(0.75, 0.85, 1.0) * (s * 0.42);
  }
  return mix(baseSky, vec3(0.11, 0.16, 0.23), 0.55);
}

vec3 applySkyWorldMorph(vec3 baseSky, vec3 dir) {
  float amt = clamp(uMorphAmount, 0.0, 1.0);
  if (amt <= 0.001 || (uMorphPreset <= 0 && uMorphPrevPreset <= 0)) {
    return baseSky;
  }
  float skyBlend = clamp(uMorphWaveRadius / 12.0, 0.0, 1.0);
  vec3 cPrev = evalSkyMorphStyle(uMorphPrevPreset, baseSky, dir);
  vec3 cNext = evalSkyMorphStyle(uMorphPreset, baseSky, dir);
  return mix(baseSky, mix(cPrev, cNext, skyBlend), amt);
}
`;

export const DEFAULT_WORLD_MORPH = {
  presetId: 0,
  prevPresetId: 0,
  waveRadius: 0.0,
  waveWidth: 0.55,
  morphAmount: 0.0,
  originX: 0.0,
  originZ: 0.0,
};

export function bindWorldMorphUniforms(gl, u, morph = null) {
  const m = morph || DEFAULT_WORLD_MORPH;
  if (u.uMorphPreset != null) gl.uniform1i(u.uMorphPreset, m.presetId | 0);
  if (u.uMorphPrevPreset != null) gl.uniform1i(u.uMorphPrevPreset, m.prevPresetId | 0);
  if (u.uMorphWaveRadius != null) gl.uniform1f(u.uMorphWaveRadius, m.waveRadius ?? 0.0);
  if (u.uMorphWaveWidth != null) gl.uniform1f(u.uMorphWaveWidth, m.waveWidth ?? 0.55);
  if (u.uMorphAmount != null) gl.uniform1f(u.uMorphAmount, m.morphAmount ?? 0.0);
  if (u.uMorphOrigin != null) gl.uniform2f(u.uMorphOrigin, m.originX ?? 0.0, m.originZ ?? 0.0);
}

export function bindLightingUniforms(gl, u, lighting = DEFAULT_LIGHTING) {
  const L = lighting || DEFAULT_LIGHTING;
  const f1 = (k, v) => { if (u[k] != null) gl.uniform1f(u[k], v); };
  const f3 = (k, v) => { if (u[k] != null) gl.uniform3f(u[k], v[0], v[1], v[2]); };
  f1('uShaded', L.shaded ? 1.0 : 0.0);
  f1('uAmbient', L.ambient ?? 0.45);
  f1('uBaseLight', L.baseLight ?? 0.55);
  f1('uRoomBrightness', L.roomBrightness ?? 1.0);
  f1('uSpotOn', L.spotOn ? 1.0 : 0.0);
  f3('uSpotPos', L.spotPos || [0, 1.5, 3]);
  f3('uSpotDir', L.spotDir || [0, 0, -1]);
  f1('uSpotCosInner', Math.cos((L.spotInnerDeg ?? 10) * DEG2RAD));
  f1('uSpotCosOuter', Math.cos((L.spotOuterDeg ?? 22) * DEG2RAD));
  f1('uSpotIntensity', L.spotIntensity ?? 1.8);
  f1('uSpotRoom', L.spotRoom ?? 0.28);
  f1('uFlashOn', L.flashOn ? 1.0 : 0.0);
  f3('uFlashPos', L.flashPos || [1e6, 1e6, 1e6]);
  f3('uFlashDir', L.flashDir || [0, 0, -1]);
  f1('uFlashCosInner', Math.cos((L.flashInnerDeg ?? 12) * DEG2RAD));
  f1('uFlashCosOuter', Math.cos((L.flashOuterDeg ?? 20) * DEG2RAD));
  f1('uFlashIntensity', L.flashIntensity ?? 2.4);
  f1('uFlashRange', L.flashRange ?? 4.0);
  f1('uFlashRoom', L.flashRoom ?? 0.06);
}
