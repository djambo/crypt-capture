// Headset-ready WebGL2 EWA 3D Gaussian Splatting (3DGS) rigged avatar renderer.
//
// Renders true oriented, anisotropic 3D Gaussians as instanced screen-aligned
// 3-sigma quads (TRIANGLE_STRIP, NOT gl_PointSize dots):
// - Universal mobile/XR attribute packing into 4 NEAREST 2D textures of size
//   1024 x ceil(count / 1024) read strictly via texelFetch (3x RGBA32F +
//   1x RGBA32UI). Requires ZERO WebGL2 extensions (no OES_texture_float_linear,
//   no EXT_color_buffer_float) -> works on desktop, Pixel Fold, Quest 3, and
//   Vision Pro WebXR.
// - 4-bone Linear Blend Skinning (up to 16 bones) + uModelMat (captureMat /
//   worldScale) transforming both mean and 3D covariance:
//     Sigma_w = A * R * diag(s^2 * uSplatScale^2) * R^T * A^T
//     Sigma_c = W * Sigma_w * W^T
//     Sigma_2d = J * Sigma_c * J^T + 0.3 * I   (factored as (J*T)*(J*T)^T)
//   with exact OpenGL-space perspective Jacobian J (supports off-center
//   asymmetric WebXR projection matrices and 1.3x frustum-edge clamping).
// - Hybrid Fill mode pushes depth away along the view ray by uDepthBiasM
//   (default 0.018 m, scaled by uModelMat) while keeping 2D projection and
//   covariance centered on the true surface, with DEPTH_TEST LEQUAL and
//   depthMask(false) so live Kinect depth wins cleanly and 3DGS fills occluded
//   regions without z-fighting.
// - Premultiplied alpha back-to-front compositing (ONE, ONE_MINUS_SRC_ALPHA)
//   into the linear HDR scene FBO on desktop or tone-mapped sRGB via
//   encodeSceneColor() in WebXR directOutput mode.
// - Strictly zero protocol/ imports and zero gl.getParameter/gl.isEnabled
//   readbacks inside render().

import {
  COLOR_MODE_GLSL,
  COLOR_MODE_MAP,
  COMMON_MATH,
  DEFAULT_LIGHTING,
  DIRECT_OUT_GLSL,
  HEADER,
  LIGHTING_GLSL,
  bindDirectOutputUniforms,
  bindLightingUniforms,
} from '../shader_common.js';
import {
  createDataTexture,
  createDynamicBuffer,
  deleteDynamicBuffer,
  restoreDefaultDrawState,
  uploadDynamicBuffer,
} from '../gl_utils.js';
import {
  IDENTITY_M4,
  SURFACE_COLOR_GLSL,
  getCachedProgram,
  getMaxTextureSize,
} from './frame_geom.js';
import { srgbToLin3 } from '../palette.js';
import {
  computeSkinningMatrices,
  createPoseSmoother,
  hasTorsoAnchor,
} from '../avatar_rig.js';
import {
  AvatarSortClient,
  computeViewRowZ,
} from './avatar_sort_worker.js';

export const AVATAR_TEX_WIDTH = 1024;
export const MAX_AVATAR_BONES = 16;
export const DEFAULT_HYBRID_DEPTH_BIAS_M = 0.018;
export const DEFAULT_MAX_RADIUS_PX = 256.0;
export const DEFAULT_EWA_FILTER = 0.3;

// Cohesive cool silver-ice linear tint used in 'sensor' and 'hologram' color modes
// when the caller does not specify `opts.tintColor` (never applied in 'rgb' mode).
export const DEFAULT_AVATAR_TINT_LIN = Object.freeze(srgbToLin3([0.68, 0.78, 0.96]));

const PROG_KEY = 'crypt_avatar_3dgs_v1';
const QUAD_VERTS = new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]);
const MIN_CAM_DEPTH_M = 0.05;
const FRUSTUM_CLAMP_MARGIN = 1.3;

export const AVATAR_3DGS_VS = `${HEADER}
precision highp usampler2D;
${COMMON_MATH}

layout(location = 0) in vec2 aQuad;
layout(location = 1) in uint aSplatIndex;

uniform sampler2D uTexPos;    // RGBA32F: (x, y, z, 0)
uniform sampler2D uTexScale;  // RGBA32F: (sx, sy, sz, 0)
uniform sampler2D uTexQuat;   // RGBA32F: (qx, qy, qz, qw)
uniform usampler2D uTexAttr;  // RGBA32UI: (rgba, boneIdx, boneWeights, normConf)

uniform int uCount;
uniform float uHasRig;
uniform float uHasNormals;
uniform mat4 uBoneMats[${MAX_AVATAR_BONES}];
uniform mat4 uModelMat;
uniform mat4 uView;
uniform mat4 uProj;
uniform vec2 uViewport;
uniform vec3 uCamPos;
uniform float uSplatScale;
uniform float uOpacity;
uniform float uDepthBiasM;
uniform float uMaxRadiusPx;

out vec2 vQuad;
out vec4 vColorAlpha;
out vec3 vWorldPos;
out vec3 vWorldNormal;
out float vViewDepth;

vec4 unpackBytes(uint p) {
  return vec4(
    float(p & 255u),
    float((p >> 8u) & 255u),
    float((p >> 16u) & 255u),
    float((p >> 24u) & 255u)
  );
}

mat3 quatToMat3(vec4 qIn) {
  float ql2 = dot(qIn, qIn);
  vec4 q = (ql2 > 1e-12) ? (qIn * inversesqrt(ql2)) : vec4(0.0, 0.0, 0.0, 1.0);
  float x = q.x, y = q.y, z = q.z, w = q.w;
  float x2 = x + x, y2 = y + y, z2 = z + z;
  float xx = x * x2, xy = x * y2, xz = x * z2;
  float yy = y * y2, yz = y * z2, zz = z * z2;
  float wx = w * x2, wy = w * y2, wz = w * z2;
  // Column-major local -> canonical rotation matrix.
  return mat3(
    vec3(1.0 - (yy + zz), xy + wz,         xz - wy),
    vec3(xy - wz,         1.0 - (xx + zz), yz + wx),
    vec3(xz + wy,         yz - wx,         1.0 - (xx + yy))
  );
}

void main() {
  gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
  vQuad = aQuad;
  vColorAlpha = vec4(0.0);
  vWorldPos = vec3(0.0);
  vWorldNormal = vec3(0.0, 0.0, 1.0);
  vViewDepth = 0.0;

  if (uCount <= 0 || aSplatIndex >= uint(uCount)) return;

  ivec2 tc = ivec2(int(aSplatIndex & 1023u), int(aSplatIndex >> 10u));
  uvec4 attr = texelFetch(uTexAttr, tc, 0);
  vec4 rgba = unpackBytes(attr.x) * (1.0 / 255.0);
  float alpha = rgba.a * clamp(uOpacity, 0.0, 1.0);
  if (alpha < (1.0 / 255.0)) return;

  vec3 pCanon = texelFetch(uTexPos, tc, 0).xyz;
  vec3 sCanon = texelFetch(uTexScale, tc, 0).xyz;
  vec4 qCanon = texelFetch(uTexQuat, tc, 0);

  if (any(isnan(pCanon)) || any(isinf(pCanon)) ||
      any(isnan(sCanon)) || any(isinf(sCanon)) ||
      any(isnan(qCanon)) || any(isinf(qCanon))) {
    return;
  }
  if (sCanon.x <= 0.0 || sCanon.y <= 0.0 || sCanon.z <= 0.0) return;

  mat4 M = mat4(1.0);
  if (uHasRig > 0.5) {
    vec4 bw = unpackBytes(attr.z);
    float wSum = bw.x + bw.y + bw.z + bw.w;
    if (wSum > 1e-6) {
      vec4 wn = bw / wSum;
      int b0 = clamp(int(attr.y & 255u), 0, ${MAX_AVATAR_BONES - 1});
      int b1 = clamp(int((attr.y >> 8u) & 255u), 0, ${MAX_AVATAR_BONES - 1});
      int b2 = clamp(int((attr.y >> 16u) & 255u), 0, ${MAX_AVATAR_BONES - 1});
      int b3 = clamp(int((attr.y >> 24u) & 255u), 0, ${MAX_AVATAR_BONES - 1});
      M = wn.x * uBoneMats[b0] +
          wn.y * uBoneMats[b1] +
          wn.z * uBoneMats[b2] +
          wn.w * uBoneMats[b3];
    }
  }

  vec3 pWorld = (uModelMat * (M * vec4(pCanon, 1.0))).xyz;
  vec3 pCam = (uView * vec4(pWorld, 1.0)).xyz;
  if (any(isnan(pCam)) || any(isinf(pCam)) || pCam.z > -0.05) return;

  vec4 clip = uProj * vec4(pCam, 1.0);
  if (clip.w <= 0.02 || isnan(clip.w) || isinf(clip.w)) return;
  vec2 ndcCenter = clip.xy / clip.w;

  // Optional Hybrid Fill depth push along the view ray (keeps 2D screen
  // projection and covariance centered on the unbiased surface).
  float modelScale = length(uModelMat[0].xyz);
  float biasM = uDepthBiasM * ((modelScale > 1e-4) ? modelScale : 1.0);
  float ndcZ = clip.z / clip.w;
  if (biasM != 0.0) {
    float camDist = length(pCam);
    if (camDist > 1e-4) {
      float biasedDist = max(camDist + biasM, 0.05);
      vec3 pCamBias = pCam * (biasedDist / camDist);
      vec4 clipBias = uProj * vec4(pCamBias, 1.0);
      if (clipBias.w > 0.02) {
        ndcZ = clipBias.z / clipBias.w;
      }
    }
  }
  if (isnan(ndcZ) || isinf(ndcZ) || ndcZ < -1.0 || ndcZ > 1.0) return;

  // Factored 3D covariance: Sigma_c = T * T^T, where T = W * A * R * diag(s).
  // Matches W * (A * R * diag(s^2) * R^T * A^T) * W^T while staying strictly PSD.
  mat3 A = mat3(uModelMat) * mat3(M);
  mat3 R = quatToMat3(qCanon);
  vec3 s = max(sCanon, vec3(1e-6)) * max(uSplatScale, 0.01);
  mat3 RS = mat3(R[0] * s.x, R[1] * s.y, R[2] * s.z);
  mat3 W = mat3(uView);
  mat3 T = W * (A * RS);

  // Exact OpenGL perspective Jacobian (pCam.z < 0, tz = -pCam.z > 0, +Y up):
  //   ndc.x = P[0][0] * (x / tz) - P[2][0]
  //   ndc.y = P[1][1] * (y / tz) - P[2][1]
  //   dsx/dx = fx / tz,  dsx/dz = +fx * (x / tz) / tz
  //   dsy/dy = fy / tz,  dsy/dz = +fy * (y / tz) / tz
  // Off-center WebXR terms P[2][0], P[2][1] shift the asymmetric clamp window.
  vec2 vp = max(uViewport, vec2(1.0));
  float p00 = uProj[0][0];
  float p11 = uProj[1][1];
  if (abs(p00) < 1e-6 || abs(p11) < 1e-6) return;
  float fx = 0.5 * p00 * vp.x;
  float fy = 0.5 * p11 * vp.y;

  float tz = -pCam.z;
  float invTz = 1.0 / tz;
  float txA = (uProj[2][0] - 1.3) / p00;
  float txB = (uProj[2][0] + 1.3) / p00;
  float tyA = (uProj[2][1] - 1.3) / p11;
  float tyB = (uProj[2][1] + 1.3) / p11;
  float tx = clamp(pCam.x * invTz, min(txA, txB), max(txA, txB));
  float ty = clamp(pCam.y * invTz, min(tyA, tyB), max(tyA, tyB));

  vec3 j0 = vec3(fx * invTz, 0.0, fx * tx * invTz);
  vec3 j1 = vec3(0.0, fy * invTz, fy * ty * invTz);

  // Sigma_2d = (J * T) * (J * T)^T + 0.3 * I (EWA anti-aliasing low-pass filter).
  vec3 jt0 = vec3(dot(j0, T[0]), dot(j0, T[1]), dot(j0, T[2]));
  vec3 jt1 = vec3(dot(j1, T[0]), dot(j1, T[1]), dot(j1, T[2]));
  float cov00 = dot(jt0, jt0) + 0.3;
  float cov01 = dot(jt0, jt1);
  float cov11 = dot(jt1, jt1) + 0.3;
  if (isnan(cov00) || isnan(cov01) || isnan(cov11) ||
      isinf(cov00) || isinf(cov01) || isinf(cov11)) {
    return;
  }

  // Exact 2x2 symmetric eigen-decomposition (cancellation-safe branch).
  float mid = 0.5 * (cov00 + cov11);
  float halfDiff = 0.5 * (cov00 - cov11);
  float disc = sqrt(max(halfDiff * halfDiff + cov01 * cov01, 0.0));
  float lambda1 = max(mid + disc, 0.1);
  float lambda2 = max(mid - disc, 0.1);

  vec2 v1;
  if (abs(cov01) > 1e-7) {
    vec2 raw = (cov00 >= cov11)
      ? vec2(lambda1 - cov11, cov01)
      : vec2(cov01, lambda1 - cov00);
    float rl2 = dot(raw, raw);
    v1 = (rl2 > 1e-16) ? (raw * inversesqrt(rl2)) : vec2(1.0, 0.0);
  } else {
    v1 = (cov00 >= cov11) ? vec2(1.0, 0.0) : vec2(0.0, 1.0);
  }
  vec2 v2 = vec2(-v1.y, v1.x);

  float maxR = max(uMaxRadiusPx, 1.0);
  float r1 = min(3.0 * sqrt(lambda1), maxR);
  float r2 = min(3.0 * sqrt(lambda2), maxR);

  // Frustum cull with splat's actual 3-sigma major-axis screen margin.
  vec2 padNdc = vec2(r1 * 2.0) / vp + vec2(0.05);
  if (isnan(ndcCenter.x) || isnan(ndcCenter.y) ||
      abs(ndcCenter.x) > 1.0 + padNdc.x ||
      abs(ndcCenter.y) > 1.0 + padNdc.y) {
    return;
  }

  vec2 offsetPx = v1 * (aQuad.x * r1) + v2 * (aQuad.y * r2);
  vec2 offsetNdc = offsetPx * (2.0 / vp);
  gl_Position = vec4(ndcCenter + offsetNdc, ndcZ, 1.0);

  vec3 V = safeNormalize(uCamPos - pWorld, vec3(0.0, 0.0, 1.0));
  vec3 nWorld = V;
  if (uHasNormals > 0.5) {
    vec4 nc = unpackBytes(attr.w);
    vec3 nCanon = (nc.xyz - vec3(128.0)) * (1.0 / 127.0);
    if (dot(nCanon, nCanon) > 1e-4) {
      // Cofactor matrix handles non-uniform scale/LBS shear without matrix inverse.
      mat3 cof = mat3(cross(A[1], A[2]), cross(A[2], A[0]), cross(A[0], A[1]));
      nWorld = safeNormalize(cof * nCanon, safeNormalize(A * nCanon, V));
    } else {
      nWorld = safeNormalize(A * R[2], V);
    }
  } else {
    nWorld = safeNormalize(A * R[2], V);
  }
  if (dot(nWorld, V) < 0.0) nWorld = -nWorld;

  vQuad = aQuad;
  vColorAlpha = vec4(rgba.rgb, alpha);
  vWorldPos = pWorld;
  vWorldNormal = nWorld;
  vViewDepth = tz;
}
`;

export const AVATAR_3DGS_FS = `${HEADER}
${COMMON_MATH}
${COLOR_MODE_GLSL}
${LIGHTING_GLSL}
${SURFACE_COLOR_GLSL}
${DIRECT_OUT_GLSL}

uniform int uColorMode;       // 0=sensor, 1=hologram, 2=rgb, 3=depth, 4=ir
uniform float uApplyLighting; // 1 = applyCaptureLighting, 0 = raw linear albedo in RGB mode
uniform vec3 uCamPos;
uniform vec3 uTintColor;      // linear HDR tint for sensor/hologram modes
uniform vec2 uDepthRangeM;
uniform float uTime;

in vec2 vQuad;
in vec4 vColorAlpha;
in vec3 vWorldPos;
in vec3 vWorldNormal;
in float vViewDepth;

out vec4 fragColor;

void main() {
  float r2 = dot(vQuad, vQuad);
  if (r2 > 1.0) discard;
  float a = sanitizeScalar(vColorAlpha.a * exp(-4.5 * r2), 0.99);
  if (a < (1.0 / 255.0)) discard;

  vec3 linRgb = srgbToLinear(vColorAlpha.rgb);
  vec3 col;
  if (uColorMode == 2 && uApplyLighting < 0.5) {
    col = linRgb;
  } else {
    vec3 V = safeNormalize(uCamPos - vWorldPos, vec3(0.0, 0.0, 1.0));
    vec3 wn = safeNormalize(vWorldNormal, V);
    if (dot(wn, V) < 0.0) wn = -wn;
    vec3 Lkey = safeNormalize(vec3(0.45, 0.78, 0.44), vec3(0.0, 1.0, 0.0));
    float ndotl = clamp(dot(wn, Lkey), 0.0, 1.0);
    col = evalSurfaceColor(
      uColorMode,
      linRgb,
      uTintColor,
      vWorldPos,
      wn,
      V,
      vViewDepth,
      uDepthRangeM,
      0.0,
      0.0,
      uTime,
      ndotl
    );
  }

  // Encode (linear HDR on desktop, AgX + sRGB for WebXR directOutput) BEFORE
  // premultiplying alpha so Porter-Duff over blending has no gamma-shifted fringe.
  vec3 encoded = encodeSceneColor(col);
  fragColor = vec4(encoded * a, a);
}
`;

function clampU8(v) {
  if (!Number.isFinite(v)) return 0;
  const r = v | 0;
  return r < 0 ? 0 : (r > 255 ? 255 : r);
}

function clamp01(v) {
  if (!Number.isFinite(v)) return 0;
  return v < 0 ? 0 : (v > 1 ? 1 : v);
}

function fillIdentityBoneMats(dst, startBone = 0, endBone = MAX_AVATAR_BONES) {
  for (let b = startBone; b < endBone; b++) {
    const o = b * 16;
    dst[o] = 1; dst[o + 1] = 0; dst[o + 2] = 0; dst[o + 3] = 0;
    dst[o + 4] = 0; dst[o + 5] = 1; dst[o + 6] = 0; dst[o + 7] = 0;
    dst[o + 8] = 0; dst[o + 9] = 0; dst[o + 10] = 1; dst[o + 11] = 0;
    dst[o + 12] = 0; dst[o + 13] = 0; dst[o + 14] = 0; dst[o + 15] = 1;
  }
}

function extractCamPosFromView(view, out) {
  // Inverse of rigid column-major view matrix: eye = -R^T * t.
  const tx = view[12], ty = view[13], tz = view[14];
  out[0] = -(view[0] * tx + view[1] * ty + view[2] * tz);
  out[1] = -(view[4] * tx + view[5] * ty + view[6] * tz);
  out[2] = -(view[8] * tx + view[9] * ty + view[10] * tz);
  return out;
}

function resolveColorModeIndex(colorMode, matchColorMode = true) {
  if (matchColorMode === false) return COLOR_MODE_MAP.rgb;
  if (typeof colorMode === 'number' && Number.isInteger(colorMode) && colorMode >= 0 && colorMode <= 4) {
    return colorMode;
  }
  if (typeof colorMode === 'string' && Object.prototype.hasOwnProperty.call(COLOR_MODE_MAP, colorMode)) {
    return COLOR_MODE_MAP[colorMode];
  }
  return COLOR_MODE_MAP.rgb;
}

/**
 * Pack a parsed CPG1 avatar into 4 flat 2D texture buffers of dimensions
 * `1024 x ceil(count / 1024)` (3x RGBA32F + 1x RGBA32UI).
 */
export function packAvatarTextures(parsed) {
  const count = parsed.count | 0;
  const width = AVATAR_TEX_WIDTH;
  const height = Math.max(1, Math.ceil(count / width));
  const texels = width * height;

  const posData = new Float32Array(texels * 4);
  const scaleData = new Float32Array(texels * 4);
  const quatData = new Float32Array(texels * 4);
  const attrData = new Uint32Array(texels * 4);

  const pos = parsed.positions;
  const scl = parsed.scales;
  const quat = parsed.quats;
  const rgba = parsed.rgba || null;
  const bIdx = parsed.boneIdx || null;
  const bW = parsed.boneWeights || null;
  const norm = parsed.normals || null;
  const conf = parsed.confidence || null;
  const normIsFloat = norm instanceof Float32Array || norm instanceof Float64Array;
  const maxBone = MAX_AVATAR_BONES - 1;

  for (let i = 0; i < count; i++) {
    const i3 = i * 3;
    const i4 = i * 4;

    posData[i4] = pos[i3];
    posData[i4 + 1] = pos[i3 + 1];
    posData[i4 + 2] = pos[i3 + 2];

    scaleData[i4] = scl[i3];
    scaleData[i4 + 1] = scl[i3 + 1];
    scaleData[i4 + 2] = scl[i3 + 2];

    quatData[i4] = quat[i4];
    quatData[i4 + 1] = quat[i4 + 1];
    quatData[i4 + 2] = quat[i4 + 2];
    quatData[i4 + 3] = quat[i4 + 3];

    const r = rgba ? clampU8(rgba[i4]) : 255;
    const g = rgba ? clampU8(rgba[i4 + 1]) : 255;
    const b = rgba ? clampU8(rgba[i4 + 2]) : 255;
    const a = rgba ? clampU8(rgba[i4 + 3]) : 255;

    const b0 = bIdx ? Math.min(clampU8(bIdx[i4]), maxBone) : 0;
    const b1 = bIdx ? Math.min(clampU8(bIdx[i4 + 1]), maxBone) : 0;
    const b2 = bIdx ? Math.min(clampU8(bIdx[i4 + 2]), maxBone) : 0;
    const b3 = bIdx ? Math.min(clampU8(bIdx[i4 + 3]), maxBone) : 0;

    const w0 = bW ? clampU8(bW[i4]) : 255;
    const w1 = bW ? clampU8(bW[i4 + 1]) : 0;
    const w2 = bW ? clampU8(bW[i4 + 2]) : 0;
    const w3 = bW ? clampU8(bW[i4 + 3]) : 0;

    let nxU8 = 128;
    let nyU8 = 128;
    let nzU8 = 255;
    if (norm) {
      if (normIsFloat) {
        const fx = Math.max(-1, Math.min(1, Number.isFinite(norm[i3]) ? norm[i3] : 0));
        const fy = Math.max(-1, Math.min(1, Number.isFinite(norm[i3 + 1]) ? norm[i3 + 1] : 0));
        const fz = Math.max(-1, Math.min(1, Number.isFinite(norm[i3 + 2]) ? norm[i3 + 2] : 0));
        nxU8 = clampU8(Math.round(fx * 127) + 128);
        nyU8 = clampU8(Math.round(fy * 127) + 128);
        nzU8 = clampU8(Math.round(fz * 127) + 128);
      } else {
        nxU8 = clampU8(norm[i3] + 128);
        nyU8 = clampU8(norm[i3 + 1] + 128);
        nzU8 = clampU8(norm[i3 + 2] + 128);
      }
    }
    const cf = conf ? clampU8(conf[i]) : 255;

    attrData[i4] = (r | (g << 8) | (b << 16) | (a << 24)) >>> 0;
    attrData[i4 + 1] = (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)) >>> 0;
    attrData[i4 + 2] = (w0 | (w1 << 8) | (w2 << 16) | (w3 << 24)) >>> 0;
    attrData[i4 + 3] = (nxU8 | (nyU8 << 8) | (nzU8 << 16) | (cf << 24)) >>> 0;
  }

  // Keep padded tail texels valid unit quaternions (alpha remains 0).
  for (let i = count; i < texels; i++) {
    quatData[i * 4 + 3] = 1.0;
  }

  const vramBytes =
    posData.byteLength +
    scaleData.byteLength +
    quatData.byteLength +
    attrData.byteLength;

  return { width, height, posData, scaleData, quatData, attrData, vramBytes };
}

function mulM3ColMajor(a, b) {
  const out = new Float64Array(9);
  for (let col = 0; col < 3; col++) {
    const o = col * 3;
    const b0 = b[o], b1 = b[o + 1], b2 = b[o + 2];
    out[o] = a[0] * b0 + a[3] * b1 + a[6] * b2;
    out[o + 1] = a[1] * b0 + a[4] * b1 + a[7] * b2;
    out[o + 2] = a[2] * b0 + a[5] * b1 + a[8] * b2;
  }
  return out;
}

function m3FromM4F64(m) {
  return new Float64Array([
    m[0], m[1], m[2],
    m[4], m[5], m[6],
    m[8], m[9], m[10],
  ]);
}

function mulM4Vec4(m, x, y, z, w) {
  return [
    m[0] * x + m[4] * y + m[8] * z + m[12] * w,
    m[1] * x + m[5] * y + m[9] * z + m[13] * w,
    m[2] * x + m[6] * y + m[10] * z + m[14] * w,
    m[3] * x + m[7] * y + m[11] * z + m[15] * w,
  ];
}

/**
 * Pure-JS exact mirror of `AVATAR_3DGS_VS` EWA 2D projection and 2x2
 * eigen-decomposition, for deterministic Node unit testing and diagnostics.
 * All matrices are column-major 4x4 (matching WebGL2 / `math3d.js`).
 */
export function projectGaussianEwa2D({
  pos,
  scale,
  quat = [0, 0, 0, 1],
  boneIdx = null,
  boneWeights = null,
  boneMats = null,
  modelMat = IDENTITY_M4,
  view,
  proj,
  viewportW,
  viewportH,
  splatScale = 1.0,
  depthBiasM = 0.0,
  maxRadiusPx = DEFAULT_MAX_RADIUS_PX,
  ewaFilter = DEFAULT_EWA_FILTER,
}) {
  if (!pos || !scale || !view || !proj) {
    return { culled: true, reason: 'missing_input' };
  }
  if (!Number.isFinite(pos[0]) || !Number.isFinite(pos[1]) || !Number.isFinite(pos[2]) ||
      !Number.isFinite(scale[0]) || !Number.isFinite(scale[1]) || !Number.isFinite(scale[2]) ||
      !Number.isFinite(quat[0]) || !Number.isFinite(quat[1]) ||
      !Number.isFinite(quat[2]) || !Number.isFinite(quat[3])) {
    return { culled: true, reason: 'non_finite' };
  }
  if (scale[0] <= 0 || scale[1] <= 0 || scale[2] <= 0) {
    return { culled: true, reason: 'non_positive_scale' };
  }

  const M = new Float64Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1,
  ]);
  const numBones = (boneMats && boneMats.length >= 16) ? ((boneMats.length / 16) | 0) : 0;
  if (numBones > 0 && boneIdx && boneWeights) {
    const w0 = boneWeights[0] || 0;
    const w1 = boneWeights[1] || 0;
    const w2 = boneWeights[2] || 0;
    const w3 = boneWeights[3] || 0;
    const wSum = w0 + w1 + w2 + w3;
    if (wSum > 1e-6) {
      const ws = [w0 / wSum, w1 / wSum, w2 / wSum, w3 / wSum];
      const maxB = Math.min(numBones, MAX_AVATAR_BONES) - 1;
      M.fill(0);
      for (let k = 0; k < 4; k++) {
        const wk = ws[k];
        if (wk === 0) continue;
        const bk = Math.max(0, Math.min(maxB, boneIdx[k] | 0)) * 16;
        for (let e = 0; e < 16; e++) {
          M[e] += wk * boneMats[bk + e];
        }
      }
    }
  }

  const mm = modelMat || IDENTITY_M4;
  const pSkin = mulM4Vec4(M, pos[0], pos[1], pos[2], 1);
  const pW4 = mulM4Vec4(mm, pSkin[0], pSkin[1], pSkin[2], 1);
  const pWorld = [pW4[0], pW4[1], pW4[2]];
  const pC4 = mulM4Vec4(view, pWorld[0], pWorld[1], pWorld[2], 1);
  const pCam = [pC4[0], pC4[1], pC4[2]];

  if (!Number.isFinite(pCam[0]) || !Number.isFinite(pCam[1]) || !Number.isFinite(pCam[2]) ||
      pCam[2] > -MIN_CAM_DEPTH_M) {
    return { culled: true, reason: 'behind_near', pWorld, pCam };
  }

  const clip = mulM4Vec4(proj, pCam[0], pCam[1], pCam[2], 1);
  if (!(clip[3] > 0.02) || !Number.isFinite(clip[3])) {
    return { culled: true, reason: 'clip_w', pWorld, pCam };
  }
  const ndcCenter = [clip[0] / clip[3], clip[1] / clip[3]];

  const modelScale = Math.hypot(mm[0], mm[1], mm[2]);
  const biasM = depthBiasM * (modelScale > 1e-4 ? modelScale : 1.0);
  let ndcZ = clip[2] / clip[3];
  if (biasM !== 0) {
    const camDist = Math.hypot(pCam[0], pCam[1], pCam[2]);
    if (camDist > 1e-4) {
      const k = Math.max(camDist + biasM, MIN_CAM_DEPTH_M) / camDist;
      const cb = mulM4Vec4(proj, pCam[0] * k, pCam[1] * k, pCam[2] * k, 1);
      if (cb[3] > 0.02) ndcZ = cb[2] / cb[3];
    }
  }
  if (!Number.isFinite(ndcZ) || ndcZ < -1.0 || ndcZ > 1.0) {
    return { culled: true, reason: 'ndc_z', pWorld, pCam, ndcCenter, ndcZ };
  }

  const ql2 = quat[0] * quat[0] + quat[1] * quat[1] + quat[2] * quat[2] + quat[3] * quat[3];
  const qInv = ql2 > 1e-12 ? 1 / Math.sqrt(ql2) : 0;
  const qx = ql2 > 1e-12 ? quat[0] * qInv : 0;
  const qy = ql2 > 1e-12 ? quat[1] * qInv : 0;
  const qz = ql2 > 1e-12 ? quat[2] * qInv : 0;
  const qw = ql2 > 1e-12 ? quat[3] * qInv : 1;
  const x2 = qx + qx, y2 = qy + qy, z2 = qz + qz;
  const xx = qx * x2, xy = qx * y2, xz = qx * z2;
  const yy = qy * y2, yz = qy * z2, zz = qz * z2;
  const wx = qw * x2, wy = qw * y2, wz = qw * z2;

  const ss = Math.max(splatScale, 0.01);
  const sx = Math.max(scale[0], 1e-6) * ss;
  const sy = Math.max(scale[1], 1e-6) * ss;
  const sz = Math.max(scale[2], 1e-6) * ss;

  const RS = new Float64Array([
    (1 - (yy + zz)) * sx, (xy + wz) * sx,       (xz - wy) * sx,
    (xy - wz) * sy,       (1 - (xx + zz)) * sy, (yz + wx) * sy,
    (xz + wy) * sz,       (yz - wx) * sz,       (1 - (xx + yy)) * sz,
  ]);
  const A = mulM3ColMajor(m3FromM4F64(mm), m3FromM4F64(M));
  const W = m3FromM4F64(view);
  const T = mulM3ColMajor(W, mulM3ColMajor(A, RS));

  const vpW = Math.max(viewportW || 0, 1);
  const vpH = Math.max(viewportH || 0, 1);
  const p00 = proj[0];
  const p11 = proj[5];
  if (Math.abs(p00) < 1e-6 || Math.abs(p11) < 1e-6) {
    return { culled: true, reason: 'degenerate_proj', pWorld, pCam };
  }
  const fx = 0.5 * p00 * vpW;
  const fy = 0.5 * p11 * vpH;

  const tz = -pCam[2];
  const invTz = 1 / tz;
  const txA = (proj[8] - FRUSTUM_CLAMP_MARGIN) / p00;
  const txB = (proj[8] + FRUSTUM_CLAMP_MARGIN) / p00;
  const tyA = (proj[9] - FRUSTUM_CLAMP_MARGIN) / p11;
  const tyB = (proj[9] + FRUSTUM_CLAMP_MARGIN) / p11;
  const tx = Math.max(Math.min(txA, txB), Math.min(Math.max(txA, txB), pCam[0] * invTz));
  const ty = Math.max(Math.min(tyA, tyB), Math.min(Math.max(tyA, tyB), pCam[1] * invTz));

  const j0x = fx * invTz, j0z = fx * tx * invTz;
  const j1y = fy * invTz, j1z = fy * ty * invTz;

  const jt00 = j0x * T[0] + j0z * T[2];
  const jt01 = j0x * T[3] + j0z * T[5];
  const jt02 = j0x * T[6] + j0z * T[8];
  const jt10 = j1y * T[1] + j1z * T[2];
  const jt11 = j1y * T[4] + j1z * T[5];
  const jt12 = j1y * T[7] + j1z * T[8];

  const cov00 = jt00 * jt00 + jt01 * jt01 + jt02 * jt02 + ewaFilter;
  const cov01 = jt00 * jt10 + jt01 * jt11 + jt02 * jt12;
  const cov11 = jt10 * jt10 + jt11 * jt11 + jt12 * jt12 + ewaFilter;
  if (!Number.isFinite(cov00) || !Number.isFinite(cov01) || !Number.isFinite(cov11)) {
    return { culled: true, reason: 'non_finite_cov', pWorld, pCam };
  }

  const mid = 0.5 * (cov00 + cov11);
  const halfDiff = 0.5 * (cov00 - cov11);
  const disc = Math.sqrt(Math.max(halfDiff * halfDiff + cov01 * cov01, 0));
  const lambda1 = Math.max(mid + disc, 0.1);
  const lambda2 = Math.max(mid - disc, 0.1);

  let v1x;
  let v1y;
  if (Math.abs(cov01) > 1e-7) {
    const rx = cov00 >= cov11 ? (lambda1 - cov11) : cov01;
    const ry = cov00 >= cov11 ? cov01 : (lambda1 - cov00);
    const rl2 = rx * rx + ry * ry;
    if (rl2 > 1e-16) {
      const inv = 1 / Math.sqrt(rl2);
      v1x = rx * inv;
      v1y = ry * inv;
    } else {
      v1x = 1;
      v1y = 0;
    }
  } else if (cov00 >= cov11) {
    v1x = 1;
    v1y = 0;
  } else {
    v1x = 0;
    v1y = 1;
  }
  const v1 = [v1x, v1y];
  const v2 = [-v1y, v1x];

  const maxR = Math.max(maxRadiusPx, 1);
  const r1 = Math.min(3 * Math.sqrt(lambda1), maxR);
  const r2 = Math.min(3 * Math.sqrt(lambda2), maxR);

  const padX = (r1 * 2) / vpW + 0.05;
  const padY = (r1 * 2) / vpH + 0.05;
  if (!Number.isFinite(ndcCenter[0]) || !Number.isFinite(ndcCenter[1]) ||
      Math.abs(ndcCenter[0]) > 1 + padX ||
      Math.abs(ndcCenter[1]) > 1 + padY) {
    return {
      culled: true,
      reason: 'frustum',
      pWorld,
      pCam,
      ndcCenter,
      ndcZ,
      cov2d: [cov00, cov01, cov11],
      lambda1,
      lambda2,
      v1,
      v2,
      r1,
      r2,
      fx,
      fy,
    };
  }

  const cornersNdc = [];
  for (let i = 0; i < 4; i++) {
    const qax = QUAD_VERTS[i * 2];
    const qay = QUAD_VERTS[i * 2 + 1];
    const ox = v1x * (qax * r1) + v2[0] * (qay * r2);
    const oy = v1y * (qax * r1) + v2[1] * (qay * r2);
    cornersNdc.push([ndcCenter[0] + (ox * 2) / vpW, ndcCenter[1] + (oy * 2) / vpH]);
  }

  return {
    culled: false,
    pWorld,
    pCam,
    ndcCenter,
    ndcZ,
    cov2d: [cov00, cov01, cov11],
    lambda1,
    lambda2,
    v1,
    v2,
    r1,
    r2,
    fx,
    fy,
    cornersNdc,
  };
}

export class Avatar3DGSRenderer {
  constructor(gl, opts = {}) {
    const o = opts || {};
    this.gl = gl || null;
    this._disposed = false;
    this._maxRadiusPx = Number.isFinite(o.maxRadiusPx) && o.maxRadiusPx > 0
      ? o.maxRadiusPx
      : DEFAULT_MAX_RADIUS_PX;
    this._poseSmoother = o.poseSmoother || null;
    this._hasExplicitSmoother = Boolean(o.poseSmoother);

    this._count = 0;
    this._numBones = 0;
    this._hasNormals = false;
    this._hasRig = false;
    this._hasPose = false;
    this._meta = null;
    this._restBones = null;
    this._texWidth = 0;
    this._texHeight = 0;
    this._vramBytes = 0;

    this._boneMats = new Float32Array(MAX_AVATAR_BONES * 16);
    fillIdentityBoneMats(this._boneMats);
    this._activeBoneMatsView = null;
    this._prevBoneMats = new Float32Array(MAX_AVATAR_BONES * 16);
    fillIdentityBoneMats(this._prevBoneMats);
    this._poseVersion = 0;

    this._viewRowZ = new Float32Array(4);
    this._camPosScratch = [0, 0, 0];
    this._hasSortedOnce = false;
    this._sortUploads = 0;
    this._renderCount = 0;

    this._texPos = null;
    this._texScale = null;
    this._texQuat = null;
    this._texAttr = null;
    this._vao = null;
    this._quadVbo = null;
    this._indexBuf = null;

    this._sortClient = new AvatarSortClient({
      useWorker: o.useWorker !== false,
      WorkerImpl: o.WorkerImpl || null,
    });

    this._uploadOrderCb = (order, count) => {
      if (!this.gl || !this._indexBuf || count <= 0) return;
      const view = order.length === count ? order : order.subarray(0, count);
      uploadDynamicBuffer(this.gl, this._indexBuf, view, this.gl.DYNAMIC_DRAW);
      this.gl.bindBuffer(this.gl.ARRAY_BUFFER, null);
      this._sortUploads++;
      this._hasSortedOnce = true;
    };

    if (this.gl) {
      this._initGeometry();
    }
  }

  _initGeometry() {
    const gl = this.gl;
    this._vao = gl.createVertexArray();
    this._quadVbo = gl.createBuffer();
    this._indexBuf = createDynamicBuffer(gl, gl.ARRAY_BUFFER);

    gl.bindVertexArray(this._vao);

    // Location 0: static 4-vertex quad [-1, 1]^2 (TRIANGLE_STRIP, divisor 0).
    gl.bindBuffer(gl.ARRAY_BUFFER, this._quadVbo);
    gl.bufferData(gl.ARRAY_BUFFER, QUAD_VERTS, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(0, 0);

    // Location 1: per-instance uint32 sorted Gaussian index (divisor 1).
    gl.bindBuffer(gl.ARRAY_BUFFER, this._indexBuf.buf);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribIPointer(1, 1, gl.UNSIGNED_INT, 0, 0);
    gl.vertexAttribDivisor(1, 1);

    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }

  _deleteTextures() {
    const gl = this.gl;
    if (gl) {
      if (this._texPos) gl.deleteTexture(this._texPos);
      if (this._texScale) gl.deleteTexture(this._texScale);
      if (this._texQuat) gl.deleteTexture(this._texQuat);
      if (this._texAttr) gl.deleteTexture(this._texAttr);
    }
    this._texPos = null;
    this._texScale = null;
    this._texQuat = null;
    this._texAttr = null;
    this._texWidth = 0;
    this._texHeight = 0;
    this._vramBytes = 0;
  }

  _isGlUsable() {
    const gl = this.gl;
    if (!gl || this._disposed) return false;
    if (typeof gl.isContextLost === 'function' && gl.isContextLost()) return false;
    return true;
  }

  /**
   * Upload a parsed CPG1 avatar (from `parseCpg1`) into GPU data textures and
   * initialize the depth-sort worker. Resets bone matrices to identity (rest pose).
   *
   * @returns {boolean} true if a non-empty avatar was loaded.
   */
  loadAvatar(parsedCpg1) {
    if (this._disposed) return false;
    if (!parsedCpg1 || !(parsedCpg1.count > 0)) {
      this.clear();
      return false;
    }

    const count = parsedCpg1.count | 0;
    if (!parsedCpg1.positions || parsedCpg1.positions.length < count * 3 ||
        !parsedCpg1.scales || parsedCpg1.scales.length < count * 3 ||
        !parsedCpg1.quats || parsedCpg1.quats.length < count * 4) {
      throw new RangeError('Avatar3DGSRenderer.loadAvatar: missing or short positions/scales/quats');
    }

    const meta = (parsedCpg1.meta && typeof parsedCpg1.meta === 'object') ? parsedCpg1.meta : {};
    const restBones = Array.isArray(meta.rest_bones) ? meta.rest_bones : null;
    const numBones = Number.isInteger(parsedCpg1.numBones)
      ? parsedCpg1.numBones
      : (restBones ? restBones.length : 0);
    if (numBones < 0 || numBones > MAX_AVATAR_BONES) {
      throw new RangeError(
        `Avatar3DGSRenderer.loadAvatar: numBones (${numBones}) must be in 0..${MAX_AVATAR_BONES}`
      );
    }
    if (restBones && restBones.length > MAX_AVATAR_BONES) {
      throw new RangeError(
        `Avatar3DGSRenderer.loadAvatar: meta.rest_bones length (${restBones.length}) exceeds ${MAX_AVATAR_BONES}`
      );
    }

    const height = Math.ceil(count / AVATAR_TEX_WIDTH);
    if (this._isGlUsable()) {
      const maxTex = getMaxTextureSize(this.gl);
      if (height > maxTex || AVATAR_TEX_WIDTH > maxTex) {
        throw new RangeError(
          `Avatar3DGSRenderer.loadAvatar: texture ${AVATAR_TEX_WIDTH}x${height} exceeds MAX_TEXTURE_SIZE (${maxTex})`
        );
      }
    }

    const hasNormals = parsedCpg1.header && parsedCpg1.header.hasNormals !== undefined
      ? Boolean(parsedCpg1.header.hasNormals)
      : Boolean(parsedCpg1.normals && parsedCpg1.normals.length >= count * 3);
    const headerHasRig = parsedCpg1.header && parsedCpg1.header.hasRig !== undefined
      ? Boolean(parsedCpg1.header.hasRig)
      : (numBones > 0);
    const hasRig = Boolean(
      headerHasRig &&
      numBones > 0 &&
      parsedCpg1.boneIdx && parsedCpg1.boneIdx.length >= count * 4 &&
      parsedCpg1.boneWeights && parsedCpg1.boneWeights.length >= count * 4
    );

    const packed = packAvatarTextures(parsedCpg1);

    this._deleteTextures();
    if (this._isGlUsable()) {
      const gl = this.gl;
      if (gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL !== undefined) {
        gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
      }
      this._texPos = createDataTexture(
        gl, packed.width, packed.height, gl.RGBA32F, gl.RGBA, gl.FLOAT, packed.posData
      );
      this._texScale = createDataTexture(
        gl, packed.width, packed.height, gl.RGBA32F, gl.RGBA, gl.FLOAT, packed.scaleData
      );
      this._texQuat = createDataTexture(
        gl, packed.width, packed.height, gl.RGBA32F, gl.RGBA, gl.FLOAT, packed.quatData
      );
      this._texAttr = createDataTexture(
        gl, packed.width, packed.height, gl.RGBA32UI, gl.RGBA_INTEGER, gl.UNSIGNED_INT, packed.attrData
      );

      // Pre-allocate the sorted-index VBO with identity order so later sorts
      // only issue gl.bufferSubData without reallocating GPU storage.
      const initOrder = new Uint32Array(count);
      for (let i = 0; i < count; i++) initOrder[i] = i;
      uploadDynamicBuffer(gl, this._indexBuf, initOrder, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
    }

    this._count = count;
    this._numBones = numBones;
    this._hasNormals = hasNormals;
    this._hasRig = hasRig;
    this._hasPose = false;
    this._meta = meta;
    this._restBones = restBones;
    this._texWidth = packed.width;
    this._texHeight = packed.height;
    this._vramBytes = packed.vramBytes + count * 4;

    fillIdentityBoneMats(this._boneMats);
    fillIdentityBoneMats(this._prevBoneMats);
    this._activeBoneMatsView = (hasRig && numBones > 0)
      ? this._boneMats.subarray(0, numBones * 16)
      : null;
    this._poseVersion++;
    this._hasSortedOnce = false;
    if (this._poseSmoother && typeof this._poseSmoother.reset === 'function') {
      this._poseSmoother.reset();
    }

    this._sortClient.setAvatar({
      count,
      numBones: hasRig ? numBones : 0,
      positions: parsedCpg1.positions,
      boneIdx: hasRig ? parsedCpg1.boneIdx : null,
      boneWeights: hasRig ? parsedCpg1.boneWeights : null,
    });
    return true;
  }

  clear() {
    this._deleteTextures();
    this._count = 0;
    this._numBones = 0;
    this._hasNormals = false;
    this._hasRig = false;
    this._hasPose = false;
    this._meta = null;
    this._restBones = null;
    this._hasSortedOnce = false;
    this._activeBoneMatsView = null;
    fillIdentityBoneMats(this._boneMats);
    fillIdentityBoneMats(this._prevBoneMats);
    this._poseVersion++;
    if (this._poseSmoother && typeof this._poseSmoother.reset === 'function') {
      this._poseSmoother.reset();
    }
    this._sortClient.clear();
  }

  hasAvatar() {
    return !this._disposed && this._count > 0;
  }

  getMeta() {
    return this._meta;
  }

  getCount() {
    return this._count;
  }

  getBoneMatrices() {
    return this._boneMats;
  }

  _commitBoneMatsChange(activeFloats) {
    let changed = false;
    const cur = this._boneMats;
    const prev = this._prevBoneMats;
    const n = Math.min(activeFloats, cur.length);
    for (let i = 0; i < n; i++) {
      if (Math.abs(cur[i] - prev[i]) > 1e-6) {
        changed = true;
        break;
      }
    }
    if (changed) {
      prev.set(cur);
      this._poseVersion++;
    }
    return changed;
  }

  /**
   * Update LBS skinning matrices from live COCO-17 joints (dict or array,
   * Y-up capture-world meters). Defaults to frame-locked (no smoothing) so
   * Hybrid Fill stays aligned to the exact live depth frame.
   */
  setPose(liveJoints, opts = {}) {
    const o = opts || {};
    if (!this._restBones || this._restBones.length === 0 || !liveJoints) {
      if (o.holdPrevious) return this._boneMats;
      fillIdentityBoneMats(this._boneMats);
      this._hasPose = false;
      this._commitBoneMatsChange(this._boneMats.length);
      return this._boneMats;
    }

    let joints = liveJoints;
    let smoother = o.smoother || null;
    const wantSmooth = o.smooth === true ||
      (this._hasExplicitSmoother && o.smooth !== false && !o.frameLocked);
    if (!smoother && wantSmooth) {
      if (!this._poseSmoother) {
        this._poseSmoother = createPoseSmoother({ enabled: true });
      }
      smoother = this._poseSmoother;
    }
    if (smoother && typeof smoother.update === 'function') {
      joints = smoother.update(liveJoints, o.dt ?? 0, { frameLocked: Boolean(o.frameLocked) });
    }

    const anchored = hasTorsoAnchor(joints, o.minConf);
    if (!anchored && o.holdPrevious) {
      return this._boneMats;
    }

    const activeBones = Math.min(this._restBones.length, MAX_AVATAR_BONES);
    computeSkinningMatrices(this._restBones, joints, this._boneMats, o);
    if (activeBones < MAX_AVATAR_BONES) {
      fillIdentityBoneMats(this._boneMats, activeBones, MAX_AVATAR_BONES);
    }
    this._hasPose = anchored;
    this._commitBoneMatsChange(this._boneMats.length);
    return this._boneMats;
  }

  /** Directly upload column-major 4x4 skinning matrices (up to 16 bones). */
  setBoneMatrices(mats) {
    if (!mats || mats.length < 16) {
      fillIdentityBoneMats(this._boneMats);
      this._hasPose = false;
      this._commitBoneMatsChange(this._boneMats.length);
      return this._boneMats;
    }
    const nBones = Math.min(MAX_AVATAR_BONES, (mats.length / 16) | 0);
    const nFloats = nBones * 16;
    for (let i = 0; i < nFloats; i++) {
      const v = mats[i];
      this._boneMats[i] = Number.isFinite(v) ? v : ((i % 16) % 5 === 0 ? 1 : 0);
    }
    if (nBones < MAX_AVATAR_BONES) {
      fillIdentityBoneMats(this._boneMats, nBones, MAX_AVATAR_BONES);
    }
    this._hasPose = true;
    this._commitBoneMatsChange(this._boneMats.length);
    return this._boneMats;
  }

  _flushSortedOrder() {
    if (!this._isGlUsable() || this._count <= 0) return false;
    return this._sortClient.consumeReadyOrder(this._uploadOrderCb);
  }

  /**
   * Schedule (or synchronously execute on frame 1 / `forceSync`) a back-to-front
   * depth sort, and upload any newly completed sort order to the instance VBO.
   * In WebXR stereo, call this ONCE per frame using the mid-eye view matrix
   * before rendering both eyes.
   *
   * @returns {boolean} true if a new sorted index buffer was uploaded to the GPU.
   */
  prepareSort(viewMat, modelMat = null, opts = {}) {
    if (!this.hasAvatar() || !viewMat) return false;
    const forceSync = Boolean(opts && opts.forceSync) || !this._hasSortedOnce;
    computeViewRowZ(viewMat, modelMat || null, this._viewRowZ);
    this._sortClient.requestSort(this._viewRowZ, this._activeBoneMatsView, {
      forceSync,
      poseVersion: this._poseVersion,
    });
    return this._flushSortedOrder();
  }

  /**
   * Render the loaded 3DGS avatar into the currently bound framebuffer.
   * Must be called AFTER opaque scene geometry and the sky cyclorama pass
   * (since it uses `depthMask(false)` and premultiplied alpha blending).
   */
  render(ctx = null, opts = {}) {
    if (!this.hasAvatar() || !this._isGlUsable()) return;
    if (!this._texPos || !this._texScale || !this._texQuat || !this._texAttr) return;

    const o = opts || {};
    const c = ctx || {};
    if (o.mode === 'off') return;
    const mode = o.mode === 'hybrid' ? 'hybrid' : 'avatar';

    const opacity = clamp01(o.opacity !== undefined ? o.opacity : 1.0);
    if (opacity <= 0.001) return;

    const view = o.view || c.view;
    const proj = o.proj || c.proj;
    const vpW = o.viewportW ?? c.viewportW ?? 0;
    const vpH = o.viewportH ?? c.viewportH ?? 0;
    if (!view || !proj || !(vpW > 0) || !(vpH > 0)) return;

    const modelMat = o.modelMat || c.captureMat || IDENTITY_M4;
    const isXr = Boolean(c.isXr);

    // Guarantee frame 1 is always sorted; on desktop auto-trigger deduplicated
    // prepareSort if caller didn't invoke it. In WebXR stereo, avoid re-sorting
    // or swapping the index buffer mid-frame between left and right eyes.
    if (!this._hasSortedOnce) {
      this.prepareSort(view, modelMat, { forceSync: true });
    } else if (!isXr && o.autoSort !== false) {
      this.prepareSort(view, modelMat, { forceSync: false });
    }

    const gl = this.gl;
    const P = getCachedProgram(gl, PROG_KEY, AVATAR_3DGS_VS, AVATAR_3DGS_FS);
    const u = P.u;

    const depthBiasM = mode === 'hybrid'
      ? (Number.isFinite(o.depthBiasM) ? o.depthBiasM : DEFAULT_HYBRID_DEPTH_BIAS_M)
      : (o.forceDepthBias && Number.isFinite(o.depthBiasM) ? o.depthBiasM : 0.0);
    const splatScale = Number.isFinite(o.splatScale) ? Math.max(0.01, o.splatScale) : 1.0;
    const maxRadiusPx = Number.isFinite(o.maxRadiusPx) && o.maxRadiusPx > 0
      ? o.maxRadiusPx
      : this._maxRadiusPx;
    const camPos = o.camPos || c.camPos || extractCamPosFromView(view, this._camPosScratch);
    const directOutput = Boolean(o.directOutput !== undefined ? o.directOutput : c.directOutput);
    const exposure = Number.isFinite(o.exposure)
      ? o.exposure
      : (Number.isFinite(c.exposure) ? c.exposure : 1.0);
    const colorModeIdx = resolveColorModeIndex(o.colorMode, o.matchColorMode);
    const applyLighting = o.lighting !== false && o.applyLighting !== false;
    const lighting = (o.lighting && typeof o.lighting === 'object')
      ? o.lighting
      : (c.lighting || DEFAULT_LIGHTING);
    const dRange = o.depthRangeM;
    const dMin = (dRange && Number.isFinite(dRange[0])) ? dRange[0] : 0.8;
    const dMaxRaw = (dRange && Number.isFinite(dRange[1])) ? dRange[1] : 3.5;
    const dMax = dMaxRaw > dMin + 1e-3 ? dMaxRaw : dMin + 1e-3;
    const tint = (o.tintColor && o.tintColor.length >= 3) ? o.tintColor : DEFAULT_AVATAR_TINT_LIN;
    const timeSec = Number.isFinite(o.time) ? o.time : (Number.isFinite(c.time) ? c.time : 0.0);

    try {
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.depthMask(false);
      gl.disable(gl.CULL_FACE);
      gl.enable(gl.BLEND);
      if (typeof gl.blendEquation === 'function') {
        gl.blendEquation(gl.FUNC_ADD ?? 0x8006);
      }
      gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

      gl.useProgram(P.prog);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this._texPos);
      if (u.uTexPos != null) gl.uniform1i(u.uTexPos, 0);

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this._texScale);
      if (u.uTexScale != null) gl.uniform1i(u.uTexScale, 1);

      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this._texQuat);
      if (u.uTexQuat != null) gl.uniform1i(u.uTexQuat, 2);

      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, this._texAttr);
      if (u.uTexAttr != null) gl.uniform1i(u.uTexAttr, 3);

      if (u.uCount != null) gl.uniform1i(u.uCount, this._count);
      if (u.uHasRig != null) gl.uniform1f(u.uHasRig, this._hasRig ? 1.0 : 0.0);
      if (u.uHasNormals != null) gl.uniform1f(u.uHasNormals, this._hasNormals ? 1.0 : 0.0);
      if (u.uBoneMats != null) gl.uniformMatrix4fv(u.uBoneMats, false, this._boneMats);
      if (u.uModelMat != null) gl.uniformMatrix4fv(u.uModelMat, false, modelMat);
      if (u.uView != null) gl.uniformMatrix4fv(u.uView, false, view);
      if (u.uProj != null) gl.uniformMatrix4fv(u.uProj, false, proj);
      if (u.uViewport != null) gl.uniform2f(u.uViewport, vpW, vpH);
      if (u.uCamPos != null) gl.uniform3f(u.uCamPos, camPos[0], camPos[1], camPos[2]);
      if (u.uSplatScale != null) gl.uniform1f(u.uSplatScale, splatScale);
      if (u.uOpacity != null) gl.uniform1f(u.uOpacity, opacity);
      if (u.uDepthBiasM != null) gl.uniform1f(u.uDepthBiasM, depthBiasM);
      if (u.uMaxRadiusPx != null) gl.uniform1f(u.uMaxRadiusPx, maxRadiusPx);
      if (u.uColorMode != null) gl.uniform1i(u.uColorMode, colorModeIdx);
      if (u.uApplyLighting != null) gl.uniform1f(u.uApplyLighting, applyLighting ? 1.0 : 0.0);
      if (u.uTintColor != null) gl.uniform3f(u.uTintColor, tint[0], tint[1], tint[2]);
      if (u.uDepthRangeM != null) gl.uniform2f(u.uDepthRangeM, dMin, dMax);
      if (u.uTime != null) gl.uniform1f(u.uTime, timeSec);

      bindLightingUniforms(gl, u, lighting);
      bindDirectOutputUniforms(gl, u, directOutput, exposure);

      gl.bindVertexArray(this._vao);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this._count);
      this._renderCount++;
    } finally {
      // Unbind data textures (notably RGBA32UI on unit 3) so later passes
      // sampling float textures never inherit an incompatible integer binding.
      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, null);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, null);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, null);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, null);
      restoreDefaultDrawState(gl);
    }
  }

  getStats() {
    const sortStats = this._sortClient.getStats();
    const m = this._meta || {};
    return {
      id: m.id || '',
      name: m.name || '',
      tier: m.tier || '',
      backend: m.backend || '',
      count: this._count,
      numBones: this._numBones,
      hasNormals: this._hasNormals,
      hasRig: this._hasRig,
      hasPose: this._hasPose,
      texWidth: this._texWidth,
      texHeight: this._texHeight,
      vramBytes: this._vramBytes,
      poseVersion: this._poseVersion,
      sortCount: sortStats.sortCount,
      syncSortCount: sortStats.syncSortCount,
      asyncSortCount: sortStats.asyncSortCount,
      sortUploads: this._sortUploads,
      lastSortMs: sortStats.lastSortMs,
      usingWorker: sortStats.usingWorker,
      sortInFlight: sortStats.inFlight,
      renderCount: this._renderCount,
    };
  }

  dispose() {
    if (this._disposed) return;
    this._deleteTextures();
    const gl = this.gl;
    if (gl) {
      if (this._vao) { gl.deleteVertexArray(this._vao); this._vao = null; }
      if (this._quadVbo) { gl.deleteBuffer(this._quadVbo); this._quadVbo = null; }
      if (this._indexBuf) { deleteDynamicBuffer(gl, this._indexBuf); this._indexBuf = null; }
    }
    this._sortClient.dispose();
    this._count = 0;
    this._numBones = 0;
    this._meta = null;
    this._restBones = null;
    this._hasSortedOnce = false;
    this._disposed = true;
  }
}
