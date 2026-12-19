// Pure WebGL2 HDR point-cloud renderer (core / halo / floor reflection / cloud-as-particles).
// Preserves kinect_hologram_sim's GPU xy_table unprojection, 5 color modes, Fresnel/normal
// shading, ToF pulse wave sparkle, and re-beam sweep, while adding:
// - Seamless kind:'depth' (CPV3 / K4AS) and kind:'xyz' (CPV1 / CPV2) dual-VAO support
// - Zero-allocation disabled vertex attribs for optional CPV3 channels (noise/ir/flags/normals)
// - Sphere-impostor shading when normals are absent (live CPV3/CPV1/CPV2)
// - Shared lighting (roomBrightness, ambient/baseLight/shaded, cursor spotlight, VR flashlight)
// - Additive "cloud as particles" sprite mode with up to 2 world-space repeller spheres
// - WebXR direct output encoding via DIRECT_OUT_GLSL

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
  WORLD_MORPH_GLSL,
  UNPROJECT_UNIFORMS,
  bindDirectOutputUniforms,
  bindLightingUniforms,
  bindWorldMorphUniforms,
} from '../shader_common.js';
import {
  DEFAULT_RENDER_OPTIONS,
  IDENTITY_M4,
  bindUnprojectUniforms,
  captureDrawState,
  computeInvViewRot,
  computeModeScale,
  computeWavePhase,
  getCachedProgram,
  getDepthRampRange,
  getMaxPointSize,
  resolveSensorColorLin,
  restoreDrawState,
} from './frame_geom.js';

export const POINT_PASS_CORE = 0;
export const POINT_PASS_HALO = 1;
export const POINT_PASS_REFLECTION = 2;
export const POINT_PASS_PARTICLES = 3;

export const POINT_VS = `${HEADER}
${COMMON_MATH}
${COLOR_MODE_GLSL}
${UNPROJECT_UNIFORMS}

layout(location = 0) in vec3 aUOrPos;       // depth: (u, 0, 0) uint16; xyz: p_cap float32x3
layout(location = 1) in float aV;           // depth: v uint16
layout(location = 2) in float aCleanMm;     // depth: depthMm uint16
layout(location = 3) in float aNoiseDeltaMm;// depth K4AS: int16 (disabled -> 0)
layout(location = 4) in float aIr16;        // depth K4AS: uint16 (disabled -> 0)
layout(location = 5) in vec3 aRgb;          // sRGB uint8 normalized (disabled -> 1,1,1)
layout(location = 6) in float aFlags;       // depth K4AS: uint8 (disabled -> 0)
layout(location = 7) in vec3 aNormal;       // depth K4AS: optical-space normal (disabled -> 0,0,-1)

uniform float uPreUnprojected;
uniform mat4 uCaptureMat;
uniform mat4 uViewProj;
uniform vec3 uCamPos;
uniform vec3 uSensorColor;  // linear HDR (with lumBalance)
uniform int uColorMode;     // 0=sensor, 1=hologram, 2=rgb, 3=depth, 4=ir
uniform int uPass;          // 0=core, 1=halo, 2=floor reflection, 3=cloud-as-particles
uniform float uFlyingPixels;
uniform float uPointSize;
uniform float uModeScale;   // 1.0 unbinned, 1.65 2x2 binned
uniform float uProjScale;   // viewportH * 0.5 * proj[5]
uniform float uDpr;
uniform float uMaxPointSize;
uniform float uTime;
uniform float uWavePhase;
uniform float uBeamIntensity;
uniform float uSubsampleRefl;
uniform float uHasNormals;
uniform float uHasIr16;
uniform float uIsDemo;
uniform vec2 uDepthRangeM;
uniform vec3 uRepel0;
uniform vec3 uRepel1;
uniform float uRepelRadius;
uniform float uRepelStrength;

out vec3 vColor;
out vec4 vMeta;       // x=alpha/gain, y=glint, z=isFlying, w=passKind
out vec3 vWorldPos;   // un-mirrored world position for spotlight/flashlight
out vec3 vWorldNormal;
out float vPointSize;

vec3 evalRepelOffset(vec3 wp, vec3 center) {
  vec3 d = wp - center;
  float len = length(d);
  if (len >= uRepelRadius) return vec3(0.0);
  float k = smoothstep(uRepelRadius, 0.0, len);
  return safeNormalize(d, vec3(0.0, 1.0, 0.0)) * (k * uRepelStrength);
}

void main() {
  gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
  gl_PointSize = 0.0;
  vColor = vec3(0.0);
  vMeta = vec4(0.0);
  vWorldPos = vec3(0.0);
  vWorldNormal = vec3(0.0, 1.0, 0.0);
  vPointSize = 0.0;

  int flags = int(aFlags + 0.5);
  bool isFlying = (flags & 1) != 0;
  bool isRgbOcc = (flags & 2) != 0;
  bool isJoint  = (flags & 4) != 0;

  if ((isFlying && uFlyingPixels < 0.5) ||
      (uPass == 2 && (isFlying || (uSubsampleRefl > 0.5 && (gl_VertexID & 1) != 0)))) {
    return;
  }

  vec3 pWorld;
  float zMeters;
  float uCoord;
  float vCoord;

  if (uPreUnprojected > 0.5) {
    pWorld = (uCaptureMat * vec4(aUOrPos, 1.0)).xyz;
    if (uShellSep > 0.0001) {
      vec3 pullDir = safeNormalize(vec3(uSensorOrigin.x, 0.0, uSensorOrigin.z), vec3(0.0, 0.0, 1.0));
      pWorld += pullDir * uShellSep;
    }
    zMeters = length(pWorld - uSensorOrigin);
    uCoord = float(gl_VertexID & 1023);
    vCoord = float((gl_VertexID >> 10) & 1023);
  } else {
    uCoord = aUOrPos.x;
    vCoord = aV;
    if (!unprojectPoint(uCoord, vCoord, aCleanMm, aNoiseDeltaMm, pWorld, zMeters)) {
      return;
    }
  }

  vec3 rb = evalRebeam(uCoord, vCoord, pWorld.y);
  float localT = rb.x;
  float rawT = rb.y;
  float arrivalGlint = rb.z;
  if (uAssemble < 0.9999 && rawT <= 0.0005) {
    return;
  }

  float inFlight = (uAssemble < 0.9999) ? (1.0 - smoothstep(0.84, 1.0, rawT)) : 0.0;
  if (uPass == 0 && inFlight > 0.35 && (gl_VertexID & 3) != 0) {
    return;
  }

  vec3 pRender = (uAssemble < 0.9999) ? mix(uSensorOrigin, pWorld, localT) : pWorld;

  if (uPass == 3 && uRepelStrength > 0.0001 && uRepelRadius > 0.0001) {
    vec3 disp = evalRepelOffset(pRender, uRepel0) + evalRepelOffset(pRender, uRepel1);
    pRender += disp;
  }

  vec3 pLitWorld = pRender;
  float origY = pRender.y;

  if (uPass == 2) {
    if (origY < -0.01 || origY > 1.72 || uCamPos.y < 0.02) {
      return;
    }
    pRender = vec3(pRender.x, -max(origY, 0.0), pRender.z);
  }

  vec3 toCam = uCamPos - pRender;
  float viewDist = max(length(toCam), 0.12);
  vec3 V = toCam / viewDist;

  // World-space 8 mm bias for the halo pass prevents self-occlusion while
  // keeping front limbs strictly in front of the torso at every zoom distance.
  if (uPass == 1) {
    pRender += V * 0.008;
  }

  vec4 clip = uViewProj * vec4(pRender, 1.0);
  if (clip.w <= 0.02) {
    return;
  }
  gl_Position = clip;

  vec3 Vsurf = safeNormalize(uCamPos - pWorld, vec3(0.0, 0.0, 1.0));
  bool hasN = uHasNormals > 0.5;
  // K4AS normals are stored in depth-optical (camera) space, transformed by uR_d2w.
  vec3 nWorld = hasN
    ? safeNormalize(uR_d2w * aNormal, vec3(0.0, 1.0, 0.0))
    : safeNormalize(uSensorOrigin - pWorld, Vsurf);
  float rawNdv = dot(nWorld, Vsurf);
  bool isBack = rawNdv < 0.0;
  vec3 nShade = isBack ? -nWorld : nWorld;
  float ndv = clamp(abs(rawNdv), 0.0, 1.0);

  vec3 Lkey  = safeNormalize(vec3(0.45, 0.78, 0.44), vec3(0.0, 1.0, 0.0));
  vec3 Lfill = safeNormalize(vec3(-0.70, 0.35, 0.62), vec3(0.0, 1.0, 0.0));
  vec3 Hkey  = safeNormalize(Lkey + Vsurf, nShade);
  float ndlKey  = clamp(dot(nShade, Lkey), 0.0, 1.0);
  float ndlFill = clamp(dot(nShade, Lfill), 0.0, 1.0);
  float ndh     = clamp(dot(nShade, Hkey), 0.0, 1.0);
  float hemi    = 0.5 + 0.5 * (hasN ? nWorld.y : nShade.y);
  float fresnel = pow(max(1.0 - ndv, 1e-6), 2.5);
  float spec    = pow(max(ndh, 1e-6), 22.0);

  vec3 linRgb = srgbToLinear(aRgb);
  float rgbLuma = dot(linRgb, vec3(0.2126, 0.7152, 0.0722));
  bool hasIr = uHasIr16 > 0.5;
  float irNorm = hasIr
    ? clamp(sqrt(max(aIr16, 0.0) / 10500.0), 0.0, 1.25)
    : clamp(0.45 + 0.65 * sqrt(max(rgbLuma, 0.0)), 0.35, 1.15);
  float jointMul = isJoint ? 0.50 : 1.0;
  float backMul = isBack ? (hasN ? 0.48 : 0.72) : 1.0;
  float shade = (0.14 + 0.16 * hemi + 0.68 * ndlKey + 0.14 * ndlFill) *
                (0.32 + 0.78 * irNorm) * jointMul * backMul;

  // Subtle arrival sparkle synchronized with the camera's ToF pulse wave.
  float h = hash21(vec2(uCoord * 0.73, vCoord * 1.17) + vec2(uCamIndex * 13.0, 5.0));
  float waveDist = abs(fract(uWavePhase - h * 0.18 + 0.5) - 0.5);
  float pulseHit = exp(-waveDist * waveDist * 140.0) * step(0.93, fract(h * 17.31));
  float sparkle = pulseHit * 0.55 * clamp(uBeamIntensity, 0.0, 1.5) * (1.0 - inFlight);

  vec3 col;
  float haloMode = 1.0;
  if (uColorMode == 0) {
    vec3 rimCol = mix(uSensorColor, vec3(0.90, 0.96, 1.0), 0.26);
    float rimScale = hasN ? 0.82 : 0.48;
    col = uSensorColor * (shade * 1.15) +
          rimCol * (fresnel * rimScale * (0.40 + 0.60 * irNorm) * backMul) +
          mix(uSensorColor, vec3(1.0), 0.42) * (spec * 0.28 * jointMul * backMul);
    col += rimCol * sparkle;
    haloMode = 0.88;
  } else if (uColorMode == 1) {
    vec3 ice = vec3(0.11, 0.62, 0.98);
    vec3 holoBase = mix(ice, uSensorColor, 0.15);
    float scan = 0.94 + 0.06 * sin(pWorld.y * 34.0 - uTime * 2.2);
    float bandPos = fract(pWorld.y * 0.42 - uTime * 0.14) - 0.5;
    float band = exp(-(bandPos * bandPos) / 0.0038);
    vec3 rimIce = vec3(0.68, 0.93, 1.0);
    float rimScale = hasN ? 0.85 : 0.50;
    col = holoBase * (shade * 1.12 * scan) +
          rimIce * ((fresnel * rimScale + spec * 0.30) * backMul + band * 0.28);
    col += rimIce * (sparkle * 1.1);
    haloMode = 1.25;
  } else if (uColorMode == 2) {
    vec3 rgb = linRgb;
    if (isRgbOcc) {
      rgb *= vec3(0.58, 0.64, 0.74);
    }
    if (uIsDemo > 0.5 && hasN) {
      col = rgb * (1.15 * (isBack ? 0.68 : 1.0)) +
            vec3(0.65, 0.78, 0.92) * (fresnel * 0.10 * backMul);
      haloMode = 0.18;
    } else {
      // Crisp linear photo albedo; lighting and subtle impostor dome run in FS.
      col = rgb;
      haloMode = 0.10;
    }
  } else if (uColorMode == 3) {
    float span = max(uDepthRangeM.y - uDepthRangeM.x, 1e-3);
    float dt = clamp((zMeters - uDepthRangeM.x) / span, 0.0, 1.0);
    vec3 dc = depthRampLinear(dt);
    float dShade = (0.52 + 0.56 * (0.35 + 0.45 * ndlKey + 0.20 * hemi)) * (isBack && hasN ? 0.65 : 1.0);
    col = dc * (dShade * 1.18) + mix(dc, vec3(1.0), 0.3) * (fresnel * (hasN ? 0.22 : 0.10));
    haloMode = 0.36;
  } else {
    if (hasIr) {
      float g = clamp(sqrt(max(aIr16, 0.0) / 9800.0), 0.0, 1.3);
      float lum = pow(max(g, 1e-6), 1.55) * 1.08 * (isBack ? 0.65 : 1.0);
      col = vec3(0.90, 0.95, 1.0) * (lum + fresnel * 0.08);
      haloMode = 0.28;
    } else {
      // Live node streams tone-mapped active-IR grey in rgb when set_ir is on.
      col = vec3(0.90, 0.95, 1.0) * rgbLuma;
      haloMode = 0.14;
    }
  }

  if (isFlying) {
    col *= 0.52;
  }

  if (uAssemble < 0.9999) {
    vec3 glintCol = mix(uSensorColor, vec3(1.0), 0.68);
    col = mix(col, uSensorColor * 1.35 + vec3(0.08), inFlight * 0.65);
    col += glintCol * (arrivalGlint * 2.4);
    col *= smoothstep(0.0, 0.08, localT);
  }

  float worldDiam = 0.0058 * uModeScale;
  float basePx = (worldDiam * uProjScale / max(clip.w, 0.22) + 0.78 * uDpr) * max(uPointSize, 0.05);
  if (isFlying) basePx *= 0.78;
  if (inFlight > 0.01) basePx *= mix(1.0, 0.70, inFlight);

  float maxCore = min(14.0 * max(1.0, uPointSize) * uDpr, uMaxPointSize);
  float minCore = min(1.75 * uDpr, maxCore);
  float alpha = 1.0;
  float ptSize = clamp(basePx, minCore, maxCore);

  if (uPass == 1) {
    float distAtt = mix(0.072, 0.028, smoothstep(1.8, 6.2, clip.w));
    float modeBoost = (uModeScale > 1.2) ? 1.35 : 1.0;
    float glintBoost = 1.0 + arrivalGlint * 2.8 + inFlight * 1.15;
    alpha = distAtt * haloMode * modeBoost * glintBoost * (isFlying ? 0.35 : 1.0);
    float maxHalo = min(22.0 * max(1.0, uPointSize) * uDpr, uMaxPointSize);
    ptSize = clamp(ptSize * mix(1.9, 1.45, inFlight), min(2.6 * uDpr, maxHalo), maxHalo);
    if (uAssemble < 0.9999) {
      alpha *= smoothstep(0.0, 0.16, localT);
    }
  } else if (uPass == 2) {
    float hFade = exp(-max(origY, 0.0) * 1.95);
    float floorCos = clamp(V.y, 0.0, 1.0);
    float reflFres = mix(0.28, 1.0, pow(max(1.0 - floorCos, 1e-6), 2.2));
    float subBoost = (uSubsampleRefl > 0.5) ? 1.75 : 1.0;
    float modeBoost = (uModeScale > 1.2) ? 2.0 : 1.0;
    float distAtt = mix(0.034, 0.013, smoothstep(2.0, 7.0, clip.w));
    float rgbScale = (uColorMode == 2) ? 0.42 : 1.0;
    alpha = hFade * reflFres * distAtt * subBoost * modeBoost * rgbScale * (1.0 - 0.6 * inFlight);
    float blurMul = 1.55 + origY * 1.9;
    float maxRefl = min(22.0 * uDpr, uMaxPointSize);
    ptSize = clamp(ptSize * blurMul, min(2.8 * uDpr, maxRefl), maxRefl);
  } else if (uPass == 3) {
    // Soft additive glowing particle sprite ("cloud as particles").
    float distAtt = mix(0.28, 0.10, smoothstep(1.5, 6.0, clip.w));
    float modeBoost = (uModeScale > 1.2) ? 1.45 : 1.0;
    alpha = distAtt * modeBoost * (isFlying ? 0.4 : 1.0);
    float maxPart = min(28.0 * max(1.0, uPointSize) * uDpr, uMaxPointSize);
    ptSize = clamp(basePx * 1.85, min(2.2 * uDpr, maxPart), maxPart);
  }

  gl_PointSize = ptSize;
  vPointSize = ptSize;
  vColor = sanitizeHdr(col);
  vMeta = vec4(alpha, arrivalGlint + sparkle, isFlying ? 1.0 : 0.0, float(uPass));
  vWorldPos = pLitWorld;
  vWorldNormal = nShade;
}
`;

export const POINT_FS = `${HEADER}
${COMMON_MATH}
${LIGHTING_GLSL}
${WORLD_MORPH_GLSL}
${DIRECT_OUT_GLSL}

uniform int uColorMode;
uniform float uHasNormals;
uniform float uHasIr16;
uniform float uIsDemo;
uniform vec3 uCamPos;
uniform mat3 uInvViewRot;

in vec3 vColor;
in vec4 vMeta;
in vec3 vWorldPos;
in vec3 vWorldNormal;
in float vPointSize;

out vec4 fragColor;

void main() {
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(c, c);
  int passKind = int(vMeta.w + 0.5);
  bool isPhotoLike = (uColorMode == 2) || (uColorMode == 4 && uHasIr16 < 0.5);

  if (passKind == 0) {
    float rMax = mix(0.92, 0.74, smoothstep(2.0, 4.8, vPointSize));
    float rMax2 = rMax * rMax;
    if (r2 > rMax2) discard;
    float rn = clamp(r2 / max(rMax2, 1e-4), 0.0, 1.0);

    // Sphere-impostor hemisphere normal (gl_PointCoord y is top-down).
    vec2 cn = c / max(rMax, 1e-4);
    vec3 nView = vec3(cn.x, -cn.y, sqrt(max(0.0, 1.0 - rn)));
    vec3 nImpWorld = safeNormalize(uInvViewRot * nView, vWorldNormal);
    float impDiff = clamp(dot(nView, normalize(vec3(0.3, 0.5, 0.7))), 0.0, 1.0);
    vec3 wn = (uHasNormals > 0.5) ? safeNormalize(vWorldNormal, nImpWorld) : nImpWorld;

    vec3 col;
    if (uIsDemo > 0.5 && uHasNormals > 0.5) {
      // Exact kinect_hologram_sim domed jewel profile; identity gain when lights are default.
      float dome = mix(1.26, 0.44, rn);
      if (uColorMode == 2) {
        col = applyCaptureLighting(vColor * dome, vWorldPos, wn, impDiff);
      } else {
        float gain = uRoomBrightness * evalRoomFactor() + evalSpotAndFlash(vWorldPos, wn);
        col = vColor * (dome * gain);
      }
    } else if (isPhotoLike) {
      // Keep live photo RGB crisp and below bloom blowout (~0.85-1.0 * albedo).
      float dome = (uShaded > 0.5) ? 1.0 : mix(1.04, 0.78, rn);
      col = applyCaptureLighting(vColor * dome, vWorldPos, nImpWorld, impDiff);
    } else {
      // Live sensor/hologram/depth/IR16 without per-point normals: sculpted impostor dome.
      float dome = mix(1.20, 0.48, rn) * (0.78 + 0.32 * impDiff);
      float baseMul = mix(1.0, uAmbient + uBaseLight * impDiff, clamp(uShaded, 0.0, 1.0));
      float gain = uRoomBrightness * baseMul * evalRoomFactor() + evalSpotAndFlash(vWorldPos, nImpWorld);
      col = vColor * (dome * gain);
    }
    vec3 Vfs = safeNormalize(uCamPos - vWorldPos, vec3(0.0, 0.0, 1.0));
    col = applyWorldMorph(col, vWorldPos, wn, Vfs);
    fragColor = vec4(encodeSceneColor(col), 1.0);
  } else if (passKind == 1) {
    if (r2 > 1.0) discard;
    float g = exp(-r2 * 4.8) * (1.0 - r2);
    float a = sanitizeScalar(vMeta.x * g, 1.0);
    float gain = uRoomBrightness * evalRoomFactor() + evalSpotAndFlash(vWorldPos, vWorldNormal);
    fragColor = vec4(encodeAdditiveColor(vColor * (a * gain)), a);
  } else if (passKind == 2) {
    if (r2 > 1.0) discard;
    float g = exp(-r2 * 3.6) * (1.0 - r2);
    float a = sanitizeScalar(vMeta.x * g, 0.5);
    float gain = uRoomBrightness * evalRoomFactor() + evalSpotAndFlash(vWorldPos, vWorldNormal);
    fragColor = vec4(encodeAdditiveColor(vColor * (a * gain)), a);
  } else {
    // Pass 3: cloud-as-particles soft additive glowing sprite.
    if (r2 > 1.0) discard;
    float r = sqrt(max(r2, 0.0));
    float s = smoothstep(1.0, 0.0, r);
    float a = sanitizeScalar(vMeta.x * s * s, 1.0);
    vec3 nView = vec3(c.x, -c.y, sqrt(max(0.0, 1.0 - r2)));
    vec3 nImpWorld = safeNormalize(uInvViewRot * nView, vWorldNormal);
    float impDiff = clamp(dot(nView, normalize(vec3(0.3, 0.5, 0.7))), 0.0, 1.0);
    vec3 col = isPhotoLike
      ? applyCaptureLighting(vColor, vWorldPos, nImpWorld, impDiff)
      : vColor * (uRoomBrightness * evalRoomFactor() + evalSpotAndFlash(vWorldPos, nImpWorld));
    fragColor = vec4(encodeAdditiveColor(col * a), a);
  }
}
`;

const PROG_KEY = 'crypt_points_v1';

export class PointCloudRenderer {
  constructor(gl) {
    this.gl = gl;
    this.count = 0;
    this.kind = 'depth';
    this.isDemo = false;
    this.stepU = 1;
    this.stepV = 1;
    this.modeScale = 1.0;
    this.subsampleRefl = false;
    this.hasNoise = false;
    this.hasIr16 = false;
    this.hasRgb = false;
    this.hasFlags = false;
    this.hasNormals = false;
    this._syncKey = null;

    this.bufs = {
      u: createDynamicBuffer(gl),
      v: createDynamicBuffer(gl),
      depthMm: createDynamicBuffer(gl),
      noiseDeltaMm: createDynamicBuffer(gl),
      ir16: createDynamicBuffer(gl),
      rgb: createDynamicBuffer(gl),
      flags: createDynamicBuffer(gl),
      normals: createDynamicBuffer(gl),
      pos: createDynamicBuffer(gl),
    };

    // Depth-mode VAO (location 0 = u as 1-component uint16 -> aUOrPos.x).
    this.vaoDepth = gl.createVertexArray();
    gl.bindVertexArray(this.vaoDepth);
    this._ptr(0, this.bufs.u, 1, gl.UNSIGNED_SHORT, false, true);
    this._ptr(1, this.bufs.v, 1, gl.UNSIGNED_SHORT, false, true);
    this._ptr(2, this.bufs.depthMm, 1, gl.UNSIGNED_SHORT, false, true);
    this._ptr(3, this.bufs.noiseDeltaMm, 1, gl.SHORT, false, false);
    this._ptr(4, this.bufs.ir16, 1, gl.UNSIGNED_SHORT, false, false);
    this._ptr(5, this.bufs.rgb, 3, gl.UNSIGNED_BYTE, true, false);
    this._ptr(6, this.bufs.flags, 1, gl.UNSIGNED_BYTE, false, false);
    this._ptr(7, this.bufs.normals, 3, gl.FLOAT, false, false);

    // XYZ-mode VAO (location 0 = p_cap float32x3 -> aUOrPos.xyz).
    this.vaoXyz = gl.createVertexArray();
    gl.bindVertexArray(this.vaoXyz);
    this._ptr(0, this.bufs.pos, 3, gl.FLOAT, false, true);
    gl.disableVertexAttribArray(1);
    gl.disableVertexAttribArray(2);
    gl.disableVertexAttribArray(3);
    gl.disableVertexAttribArray(4);
    this._ptr(5, this.bufs.rgb, 3, gl.UNSIGNED_BYTE, true, false);
    gl.disableVertexAttribArray(6);
    gl.disableVertexAttribArray(7);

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

  uploadFrame(frame, syncKey = null) {
    if (syncKey !== null && this._syncKey === syncKey) return;
    const gl = this.gl;
    if (!frame || !(frame.count > 0)) {
      this.count = 0;
      this._syncKey = syncKey;
      return;
    }

    const n = frame.count | 0;
    this.isDemo = Boolean(frame.isDemo);
    this.modeScale = computeModeScale(frame);

    if (frame.kind === 'xyz') {
      if (!frame.positions || frame.positions.length < n * 3) {
        this.count = 0;
        this._syncKey = syncKey;
        return;
      }
      this.kind = 'xyz';
      this.stepU = 1;
      this.stepV = 1;
      this.subsampleRefl = n > 25000;
      this.hasNoise = false;
      this.hasIr16 = false;
      this.hasFlags = false;
      this.hasNormals = false;
      this.hasRgb = Boolean(frame.rgb && frame.rgb.length >= n * 3);

      gl.bindVertexArray(this.vaoXyz);
      uploadDynamicBuffer(gl, this.bufs.pos, frame.positions.subarray(0, n * 3));
      this._setAttrEnabled(5, this.hasRgb);
      if (this.hasRgb) {
        uploadDynamicBuffer(gl, this.bufs.rgb, frame.rgb.subarray(0, n * 3));
      }
      gl.bindVertexArray(null);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
      this.count = n;
      this._syncKey = syncKey;
      return;
    }

    // kind === 'depth' (CPV3 or K4AS)
    if (!frame.u || !frame.v || !frame.depthMm ||
        frame.u.length < n || frame.v.length < n || frame.depthMm.length < n) {
      this.count = 0;
      this._syncKey = syncKey;
      return;
    }
    this.kind = 'depth';
    this.stepU = Math.max(1, frame.stepU || 1);
    this.stepV = Math.max(1, frame.stepV || 1);
    this.subsampleRefl = (frame.gridW || 0) > 360 || n > 25000;
    this.hasNoise = Boolean(frame.noiseDeltaMm && frame.noiseDeltaMm.length >= n);
    this.hasIr16 = Boolean(frame.ir16 && frame.ir16.length >= n);
    this.hasRgb = Boolean(frame.rgb && frame.rgb.length >= n * 3);
    this.hasFlags = Boolean(frame.flags && frame.flags.length >= n);
    this.hasNormals = Boolean(frame.normals && frame.normals.length >= n * 3);

    gl.bindVertexArray(this.vaoDepth);
    uploadDynamicBuffer(gl, this.bufs.u, frame.u.subarray(0, n));
    uploadDynamicBuffer(gl, this.bufs.v, frame.v.subarray(0, n));
    uploadDynamicBuffer(gl, this.bufs.depthMm, frame.depthMm.subarray(0, n));

    this._setAttrEnabled(3, this.hasNoise);
    if (this.hasNoise) {
      uploadDynamicBuffer(gl, this.bufs.noiseDeltaMm, frame.noiseDeltaMm.subarray(0, n));
    }
    this._setAttrEnabled(4, this.hasIr16);
    if (this.hasIr16) {
      uploadDynamicBuffer(gl, this.bufs.ir16, frame.ir16.subarray(0, n));
    }
    this._setAttrEnabled(5, this.hasRgb);
    if (this.hasRgb) {
      uploadDynamicBuffer(gl, this.bufs.rgb, frame.rgb.subarray(0, n * 3));
    }
    this._setAttrEnabled(6, this.hasFlags);
    if (this.hasFlags) {
      uploadDynamicBuffer(gl, this.bufs.flags, frame.flags.subarray(0, n));
    }
    this._setAttrEnabled(7, this.hasNormals);
    if (this.hasNormals) {
      uploadDynamicBuffer(gl, this.bufs.normals, frame.normals.subarray(0, n * 3));
    }

    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    this.count = n;
    this._syncKey = syncKey;
  }

  /** Bind VAO, refresh global constant values for disabled attributes, and issue drawArrays. */
  drawBound() {
    if (this.count <= 0) return;
    const gl = this.gl;
    if (this.kind === 'xyz') {
      gl.bindVertexArray(this.vaoXyz);
      gl.vertexAttrib1f(1, 0.0);
      gl.vertexAttrib1f(2, 0.0);
      gl.vertexAttrib1f(3, 0.0);
      gl.vertexAttrib1f(4, 0.0);
      if (!this.hasRgb) gl.vertexAttrib3f(5, 1.0, 1.0, 1.0);
      gl.vertexAttrib1f(6, 0.0);
      gl.vertexAttrib3f(7, 0.0, 0.0, -1.0);
    } else {
      gl.bindVertexArray(this.vaoDepth);
      if (!this.hasNoise) gl.vertexAttrib1f(3, 0.0);
      if (!this.hasIr16) gl.vertexAttrib1f(4, 0.0);
      if (!this.hasRgb) gl.vertexAttrib3f(5, 1.0, 1.0, 1.0);
      if (!this.hasFlags) gl.vertexAttrib1f(6, 0.0);
      if (!this.hasNormals) gl.vertexAttrib3f(7, 0.0, 0.0, -1.0);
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
  }
}

/**
 * Draw one batched point-cloud pass across `items`.
 * Each item: `{ renderer, sensorId, slotIndex, calib, xyTex, transforms, style }`.
 */
export function drawPointPass(gl, items, ctx, opts = DEFAULT_RENDER_OPTIONS, passKind = POINT_PASS_CORE, sensorCount = 3) {
  if (!items || items.length === 0) return;
  let any = false;
  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    if (it.renderer && it.renderer.count > 0 && (it.renderer.kind === 'xyz' || it.xyTex)) {
      any = true;
      break;
    }
  }
  if (!any) return;

  const P = getCachedProgram(gl, PROG_KEY, POINT_VS, POINT_FS);
  const u = P.u;
  const saved = captureDrawState(gl);

  try {
    if (passKind === POINT_PASS_CORE) {
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LESS);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    } else if (passKind === POINT_PASS_REFLECTION) {
      gl.disable(gl.DEPTH_TEST);
      gl.depthMask(false);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
    } else {
      // HALO (1) or PARTICLES (3)
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.depthMask(false);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
    }

    gl.useProgram(P.prog);
    const colorModeIdx = COLOR_MODE_MAP[opts.colorMode] ?? 0;
    const captureMat = ctx.captureMat || IDENTITY_M4;
    const dpr = Math.max(ctx.dpr || 1, 0.5);
    const maxPt = getMaxPointSize(gl);
    const invViewRot = computeInvViewRot(ctx.view);

    if (u.uViewProj != null) gl.uniformMatrix4fv(u.uViewProj, false, ctx.viewProj);
    if (u.uCamPos != null) gl.uniform3f(u.uCamPos, ctx.camPos[0], ctx.camPos[1], ctx.camPos[2]);
    if (u.uInvViewRot != null) gl.uniformMatrix3fv(u.uInvViewRot, false, invViewRot);
    if (u.uColorMode != null) gl.uniform1i(u.uColorMode, colorModeIdx);
    if (u.uPass != null) gl.uniform1i(u.uPass, passKind);
    if (u.uFlyingPixels != null) gl.uniform1f(u.uFlyingPixels, opts.flyingPixels === false ? 0.0 : 1.0);
    if (u.uPointSize != null) gl.uniform1f(u.uPointSize, opts.pointSize ?? 1.0);
    if (u.uProjScale != null) gl.uniform1f(u.uProjScale, ctx.projScale);
    if (u.uDpr != null) gl.uniform1f(u.uDpr, dpr);
    if (u.uMaxPointSize != null) gl.uniform1f(u.uMaxPointSize, maxPt);
    if (u.uTime != null) gl.uniform1f(u.uTime, ctx.time || 0.0);
    if (u.uBeamIntensity != null) gl.uniform1f(u.uBeamIntensity, opts.beamIntensity ?? 1.0);

    const reps = opts.repellers;
    const hasReps = passKind === POINT_PASS_PARTICLES && Array.isArray(reps) && reps.length > 0;
    const r0 = hasReps && reps[0] ? reps[0] : null;
    const r1 = hasReps && reps[1] ? reps[1] : null;
    if (u.uRepel0 != null) {
      if (r0) gl.uniform3f(u.uRepel0, r0[0], r0[1], r0[2]);
      else gl.uniform3f(u.uRepel0, 1e6, 1e6, 1e6);
    }
    if (u.uRepel1 != null) {
      if (r1) gl.uniform3f(u.uRepel1, r1[0], r1[1], r1[2]);
      else gl.uniform3f(u.uRepel1, 1e6, 1e6, 1e6);
    }
    if (u.uRepelRadius != null) gl.uniform1f(u.uRepelRadius, Math.max(0, opts.repelRadius ?? 0.18));
    if (u.uRepelStrength != null) {
      const str = hasReps ? Math.max(0, Math.min(opts.repelStrength ?? 0.0, 1.0)) : 0.0;
      gl.uniform1f(u.uRepelStrength, str);
    }

    bindLightingUniforms(gl, u, ctx.lighting);
    bindWorldMorphUniforms(gl, u, opts.worldMorph || null);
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
        texUnit: 0,
      });

      const col = resolveSensorColorLin(it.style, it.sensorId, it.slotIndex);
      if (u.uSensorColor != null) gl.uniform3f(u.uSensorColor, col[0], col[1], col[2]);
      if (u.uModeScale != null) gl.uniform1f(u.uModeScale, r.modeScale);
      if (u.uSubsampleRefl != null) gl.uniform1f(u.uSubsampleRefl, r.subsampleRefl ? 1.0 : 0.0);
      if (u.uHasNormals != null) gl.uniform1f(u.uHasNormals, r.hasNormals ? 1.0 : 0.0);
      if (u.uHasIr16 != null) gl.uniform1f(u.uHasIr16, r.hasIr16 ? 1.0 : 0.0);
      if (u.uIsDemo != null) gl.uniform1f(u.uIsDemo, r.isDemo ? 1.0 : 0.0);
      if (u.uWavePhase != null) {
        gl.uniform1f(u.uWavePhase, computeWavePhase(opts, it.slotIndex, sensorCount));
      }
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
