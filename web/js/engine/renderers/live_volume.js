// Real-time WebGL2 Cinema Volumetric v9 (Stage 7: Connected-Cluster Voxel Lock,
// Floating-Crumb Suppression, 7-Tap Soft-Cone Cinema Shadows, Curvature Cavity
// AO, Energy-Conserved 3-Point Studio Lighting, Material-Aware Cloth/Skin/Hair
// BRDF & Zero-Pass FidelityFX CAS Micro-Sharpening + Stage 6 Eikonal Silhouette
// AA + Stage 5B/5A/4/3 Pipeline).
// Fuses 2..4 live Azure Kinect depth streams into a ~5.3 mm RG16F TEXTURE_3D
// live volume (176x256x176 desktop, 128x208x128 mobile/XR) coupled with a
// body-centered 96x160x96 canonical 4D memory atlas driven by live 10-bone
// COCO-17 skeleton skinning:
//   0. Canonical 4D Atlas Update (MRT RG16F SDF + RGBA8 sharpest-view color):
//      fuses ONLY head-on, high-confidence, steady live observations into
//      stationary body-centered canonical voxels (paused during fast motion).
//   1. Live World TSDF Build: motion-desync arbitration (cos^4 head-on winner
//      when free-running cameras disagree on a moving limb), zero temporal drag
//      during motion, bone-warped temporal denoising when steady, and strictly
//      carved canonical 4D geometry patching ONLY inside blind spots.
//   2. Curvature-preserving bilaterally-weighted 3D smooth + 4x4x4 Min-SDF
//      coarse occupancy skip grid (44x64x44).
//   3. Sub-voxel raymarch + sub-millimeter live depth snap, automatic
//      motion-adaptive CTEX <-> shutter-locked colorBitmap switching (zero
//      color trailing), overlap-solved 3x3 linear RGB color matrices, localized
//      magenta/chroma-spill seam guard, hybrid 640x576 live ToF normal
//      injection, 1536P micro-normals, subtle GGX studio sheen, 5-tap 3D SDF
//      AO + 4-tap 3D SDF directional soft self-shadowing, exact gl_FragDepth,
//      WebXR stereo, 1-draw 3D volumetric soft floor shadow, and 1-draw subtle
//      honed-basalt floor reflection.
// Source-agnostic WebGL2 renderer with zero network or decoder dependencies.

import { createFullscreenVao, createProgram, restoreDefaultDrawState } from '../gl_utils.js';
import { m3FromM4, m4Invert, m4InvertRigid } from '../math3d.js';
import {
  COLOR_MODE_GLSL,
  COMMON_MATH,
  DIRECT_OUT_GLSL,
  LIGHTING_GLSL,
  bindDirectOutputUniforms,
  bindLightingUniforms,
} from '../shader_common.js';
import {
  DEFAULT_RENDER_OPTIONS,
  getDepthRampRange,
  resolveSensorColorLin,
} from './frame_geom.js';
import { SkeletonWarpTracker, WARP_NUM_BONES } from './skeleton_warp.js';

export const VOL_MAX_CAMS = 4;
export const VOL_NX = 176;
export const VOL_NY = 256;
export const VOL_NZ = 176;
export const VOL_MOBILE_NX = 128;
export const VOL_MOBILE_NY = 208;
export const VOL_MOBILE_NZ = 128;
export const CANON_NX = 96;
export const CANON_NY = 160;
export const CANON_NZ = 96;
export const CANON_MOBILE_NX = 72;
export const CANON_MOBILE_NY = 120;
export const CANON_MOBILE_NZ = 72;
export const COARSE_DIV = 4;
export const COARSE_NX = VOL_NX / COARSE_DIV; // 44
export const COARSE_NY = VOL_NY / COARSE_DIV; // 64
export const COARSE_NZ = VOL_NZ / COARSE_DIV; // 44

const HEADER = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler3D;
`;

export const VOL_FULLSCREEN_VS = `${HEADER}
void main() {
  vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
  gl_Position = vec4(p, 0.0, 1.0);
}
`;

// Shared forward Brown-Conrady projection into depth grid pixel coordinates.
const PROJ_DEPTH_GLSL = `
vec3 projectToDepthGrid(
  vec3 pOpt, vec4 intr, vec4 dist0, vec4 dist1, vec2 stepUv
) {
  float z = max(pOpt.z, 1e-4);
  float x = pOpt.x / z;
  float y = pOpt.y / z;
  float r2 = min(x * x + y * y, 1.5);
  float r4 = r2 * r2;
  float r6 = r4 * r2;
  float num = 1.0 + dist0.x * r2 + dist0.y * r4 + dist1.x * r6;
  float den = max(1.0 + dist1.y * r2 + dist1.z * r4 + dist1.w * r6, 0.1);
  float rad = num / den;
  float xy = x * y;
  float xd = x * rad + 2.0 * dist0.z * xy + dist0.w * (r2 + 2.0 * x * x);
  float yd = y * rad + dist0.z * (r2 + 2.0 * y * y) + 2.0 * dist0.w * xy;
  float u = (intr.x * xd + intr.z) / max(stepUv.x, 1.0);
  float v = (intr.y * yd + intr.w) / max(stepUv.y, 1.0);
  return vec3(u, v, z);
}
`;

const DEPTH_SAMPLER_SWITCH_GLSL = `
uniform sampler2D uDepthTex0;
uniform sampler2D uDepthTex1;
uniform sampler2D uDepthTex2;
uniform sampler2D uDepthTex3;

vec4 fetchCamDepth(int idx, ivec2 ij) {
  if (idx == 0) return texelFetch(uDepthTex0, ij, 0);
  if (idx == 1) return texelFetch(uDepthTex1, ij, 0);
  if (idx == 2) return texelFetch(uDepthTex2, ij, 0);
  return texelFetch(uDepthTex3, ij, 0);
}
`;

const NORMAL_SAMPLER_SWITCH_GLSL = `
uniform sampler2D uNormalTex0;
uniform sampler2D uNormalTex1;
uniform sampler2D uNormalTex2;
uniform sampler2D uNormalTex3;

vec4 fetchCamNormal(int idx, ivec2 ij) {
  if (idx == 0) return texelFetch(uNormalTex0, ij, 0);
  if (idx == 1) return texelFetch(uNormalTex1, ij, 0);
  if (idx == 2) return texelFetch(uNormalTex2, ij, 0);
  return texelFetch(uNormalTex3, ij, 0);
}
`;

const COLOR_SAMPLER_SWITCH_GLSL = `
uniform sampler2D uColorTex0;
uniform sampler2D uColorTex1;
uniform sampler2D uColorTex2;
uniform sampler2D uColorTex3;

vec3 sampleColorTex(int idx, vec2 uv) {
  if (idx == 0) return texture(uColorTex0, uv).rgb;
  if (idx == 1) return texture(uColorTex1, uv).rgb;
  if (idx == 2) return texture(uColorTex2, uv).rgb;
  return texture(uColorTex3, uv).rgb;
}
`;

// Shared smooth 10-bone capsule distance-weighted skinning warp (Fusion4D).
const SKIN_WARP_GLSL = `
vec3 warpByBones(
  vec3 p,
  vec4 boneA[${WARP_NUM_BONES}],
  vec4 boneB[${WARP_NUM_BONES}],
  mat4 boneMat[${WARP_NUM_BONES}],
  out float totalW
) {
  vec3 acc = vec3(0.0);
  totalW = 0.0;
  for (int b = 0; b < ${WARP_NUM_BONES}; b++) {
    if (boneB[b].w < 0.5) continue;
    vec3 a = boneA[b].xyz;
    vec3 ab = boneB[b].xyz - a;
    float ab2 = max(dot(ab, ab), 1e-5);
    float t = clamp(dot(p - a, ab) / ab2, 0.0, 1.0);
    vec3 closest = a + ab * t;
    float d = length(p - closest);
    float rad = max(boneA[b].w, 0.05);
    float q = d / rad;
    float w = exp(-q * q * 2.2);
    vec3 pW = (boneMat[b] * vec4(p, 1.0)).xyz;
    acc += pW * w;
    totalW += w;
  }
  return (totalW > 1e-4) ? (acc / totalW) : p;
}
`;

// Shared multi-camera CTEX 1536P & depth-gated non-CTEX color lookup.
const SAMPLE_CAM_SRGB_GLSL = `
uniform float uHasCtex[${VOL_MAX_CAMS}];
uniform mat3 uR_g2c[${VOL_MAX_CAMS}];
uniform vec3 uT_g2c[${VOL_MAX_CAMS}];
uniform vec4 uColorIntr[${VOL_MAX_CAMS}];
uniform vec4 uColorDist0[${VOL_MAX_CAMS}];
uniform vec4 uColorDist1[${VOL_MAX_CAMS}];
uniform vec2 uColorSize[${VOL_MAX_CAMS}];
uniform vec4 uColorCrop[${VOL_MAX_CAMS}];
uniform vec2 uColorUvScale[${VOL_MAX_CAMS}];
uniform vec2 uColorUvMax[${VOL_MAX_CAMS}];
uniform float uIsIrGray[${VOL_MAX_CAMS}];

vec3 sampleCamSrgbWithUv(
  int i, vec3 pOpt, vec2 depthUv, ivec2 maxIj, bool hasD,
  out bool validColor, out vec2 outUv, out vec2 outBlurStep
) {
  validColor = false;
  outUv = vec2(0.0);
  outBlurStep = vec2(0.008);
  vec2 uvScale = uColorUvScale[i];
  vec2 uvMax = uColorUvMax[i];
  vec4 crop = uColorCrop[i];

  if (uHasCtex[i] > 0.5) {
    vec3 pc = uR_g2c[i] * pOpt + uT_g2c[i];
    if (pc.z <= 0.1) return vec3(0.0);
    float x = pc.x / pc.z;
    float y = pc.y / pc.z;
    float r2 = min(x * x + y * y, 1.5);
    float r4 = r2 * r2;
    float r6 = r4 * r2;
    vec4 d0 = uColorDist0[i];
    vec4 d1 = uColorDist1[i];
    float num = 1.0 + d0.x * r2 + d0.y * r4 + d1.x * r6;
    float den = max(1.0 + d1.y * r2 + d1.z * r4 + d1.w * r6, 0.1);
    float rad = num / den;
    float xy = x * y;
    float xd = x * rad + 2.0 * d0.z * xy + d0.w * (r2 + 2.0 * x * x);
    float yd = y * rad + d0.z * (r2 + 2.0 * y * y) + 2.0 * d0.w * xy;
    vec4 ci = uColorIntr[i];
    vec2 csz = max(uColorSize[i], vec2(1.0));
    vec2 uvFull = vec2((ci.x * xd + ci.z) / csz.x, (ci.y * yd + ci.w) / csz.y);
    vec2 span = max(crop.zw - crop.xy, vec2(1e-5));
    vec2 localUv = (uvFull - crop.xy) / span;
    if (localUv.x < 0.0 || localUv.x > 1.0 || localUv.y < 0.0 || localUv.y > 1.0) {
      return vec3(0.0);
    }
    vec2 uv = min(clamp(localUv, vec2(0.0), vec2(1.0)) * uvScale, uvMax);
    vec3 srgb = sampleColorTex(i, uv);
    validColor = true;
    outUv = uv;
    outBlurStep = clamp((vec2(12.0) / max(csz * span, vec2(32.0))) * uvScale, vec2(0.007), vec2(0.042));
    if (uIsIrGray[i] > 0.5) return vec3(srgb.r);
    return srgb;
  }

  if (hasD) {
    vec2 localUv = vec2((depthUv.x + 0.5 - crop.x) * crop.z, (depthUv.y + 0.5 - crop.y) * crop.w);
    if (localUv.x >= 0.0 && localUv.x <= 1.0 && localUv.y >= 0.0 && localUv.y <= 1.0) {
      vec2 uv = min(clamp(localUv, vec2(0.0), vec2(1.0)) * uvScale, uvMax);
      vec3 srgb = sampleColorTex(i, uv);
      if (max(srgb.r, max(srgb.g, srgb.b)) >= 0.015) {
        validColor = true;
        outUv = uv;
        outBlurStep = clamp(vec2(6.0 * crop.z, 6.0 * crop.w) * uvScale, vec2(0.008), vec2(0.045));
        if (uIsIrGray[i] > 0.5) return vec3(srgb.r);
        return srgb;
      }
    }
  }

  ivec2 cIj = clamp(ivec2(floor(depthUv + 0.5)), ivec2(0), maxIj);
  vec3 acc = vec3(0.0);
  float wS = 0.0;
  vec2 uvAcc = vec2(0.0);
  ivec2 dirs[4] = ivec2[4](ivec2(1, 0), ivec2(0, 1), ivec2(1, 1), ivec2(1, -1));
  for (int a = 0; a < 4; a++) {
    ivec2 dir = dirs[a];
    ivec2 perp = ivec2(-dir.y, dir.x);
    for (int s = 1; s <= 6; s++) {
      ivec2 nb = clamp(cIj + dir * s, ivec2(0), maxIj);
      vec4 dN = fetchCamDepth(i, nb);
      if (dN.a >= 0.5 && dN.r >= 200.0) {
        // Step 2 px deeper inside valid interior + smooth perpendicular along
        // silhouette tangent to prevent 1-pixel scanline streaking in blind spots.
        ivec2 nbIn = clamp(nb + dir * 2, ivec2(0), maxIj);
        vec4 dIn = fetchCamDepth(i, nbIn);
        ivec2 srcIj = (dIn.a >= 0.5 && dIn.r >= 200.0) ? nbIn : nb;
        vec2 luv = vec2((float(srcIj.x) + 0.5 - crop.x) * crop.z, (float(srcIj.y) + 0.5 - crop.y) * crop.w);
        if (luv.x >= 0.0 && luv.x <= 1.0 && luv.y >= 0.0 && luv.y <= 1.0) {
          vec2 uvp = min(clamp(luv, vec2(0.0), vec2(1.0)) * uvScale, uvMax);
          vec3 cP = sampleColorTex(i, uvp);
          vec2 pOff = vec2(float(perp.x) * 2.5 * crop.z, float(perp.y) * 2.5 * crop.w) * uvScale;
          vec3 cPa = sampleColorTex(i, clamp(uvp + pOff, vec2(0.0), uvMax));
          vec3 cPb = sampleColorTex(i, clamp(uvp - pOff, vec2(0.0), uvMax));
          float nTap = 1.0;
          if (max(cPa.r, max(cPa.g, cPa.b)) >= 0.02) { cP += cPa; nTap += 1.0; }
          if (max(cPb.r, max(cPb.g, cPb.b)) >= 0.02) { cP += cPb; nTap += 1.0; }
          cP /= nTap;
          if (max(cP.r, max(cP.g, cP.b)) >= 0.015) {
            float w = 1.0 / float(s);
            acc += cP * w; uvAcc += uvp * w; wS += w; break;
          }
        }
      }
    }
    for (int s = 1; s <= 6; s++) {
      ivec2 nb = clamp(cIj - dir * s, ivec2(0), maxIj);
      vec4 dN = fetchCamDepth(i, nb);
      if (dN.a >= 0.5 && dN.r >= 200.0) {
        ivec2 nbIn = clamp(nb - dir * 2, ivec2(0), maxIj);
        vec4 dIn = fetchCamDepth(i, nbIn);
        ivec2 srcIj = (dIn.a >= 0.5 && dIn.r >= 200.0) ? nbIn : nb;
        vec2 luv = vec2((float(srcIj.x) + 0.5 - crop.x) * crop.z, (float(srcIj.y) + 0.5 - crop.y) * crop.w);
        if (luv.x >= 0.0 && luv.x <= 1.0 && luv.y >= 0.0 && luv.y <= 1.0) {
          vec2 uvn = min(clamp(luv, vec2(0.0), vec2(1.0)) * uvScale, uvMax);
          vec3 cN = sampleColorTex(i, uvn);
          vec2 pOff = vec2(float(perp.x) * 2.5 * crop.z, float(perp.y) * 2.5 * crop.w) * uvScale;
          vec3 cNa = sampleColorTex(i, clamp(uvn + pOff, vec2(0.0), uvMax));
          vec3 cNb = sampleColorTex(i, clamp(uvn - pOff, vec2(0.0), uvMax));
          float nTap = 1.0;
          if (max(cNa.r, max(cNa.g, cNa.b)) >= 0.02) { cN += cNa; nTap += 1.0; }
          if (max(cNb.r, max(cNb.g, cNb.b)) >= 0.02) { cN += cNb; nTap += 1.0; }
          cN /= nTap;
          if (max(cN.r, max(cN.g, cN.b)) >= 0.015) {
            float w = 1.0 / float(s);
            acc += cN * w; uvAcc += uvn * w; wS += w; break;
          }
        }
      }
    }
  }
  if (wS > 1e-4) {
    vec3 srgb = acc / wS;
    validColor = true;
    outUv = uvAcc / wS;
    outBlurStep = clamp(vec2(6.0 * crop.z, 6.0 * crop.w) * uvScale, vec2(0.008), vec2(0.045));
    if (uIsIrGray[i] > 0.5) return vec3(srgb.r);
    return srgb;
  }
  return vec3(0.0);
}

vec3 sampleCamSrgb(int i, vec3 pOpt, vec2 depthUv, ivec2 maxIj, bool hasD, out bool validColor) {
  vec2 dummyUv;
  vec2 dummyStep;
  return sampleCamSrgbWithUv(i, pOpt, depthUv, maxIj, hasD, validColor, dummyUv, dummyStep);
}
`;

// Pass 0 (Stage 3 Fusion4D): Update stationary body-centered canonical 4D
// geometry (MRT 0: RG16F) and sharpest-view color atlas (MRT 1: RGBA8).
// Uses exact integer texelFetch on prev canonical slices -> zero resampling blur!
export const VOL_CANON_UPDATE_FS = `${HEADER}
${COMMON_MATH}
${PROJ_DEPTH_GLSL}
${DEPTH_SAMPLER_SWITCH_GLSL}
${NORMAL_SAMPLER_SWITCH_GLSL}
${COLOR_SAMPLER_SWITCH_GLSL}
${SAMPLE_CAM_SRGB_GLSL}
${SKIN_WARP_GLSL}

uniform sampler3D uPrevCanonSdf;
uniform sampler3D uPrevCanonCol;
uniform float uHasPrevCanon;

uniform int uCamCount;
uniform int uSliceZ;
uniform ivec3 uCanonDim;
uniform vec3 uCanonBoxMin;
uniform vec3 uCanonBoxMax;
uniform float uTruncM;

uniform vec4 uCanonBoneA[${WARP_NUM_BONES}];
uniform vec4 uCanonBoneB[${WARP_NUM_BONES}];
uniform mat4 uFwdBoneMats[${WARP_NUM_BONES}];

uniform mat3 uR_w2g[${VOL_MAX_CAMS}];
uniform vec3 uT_w2g[${VOL_MAX_CAMS}];
uniform mat3 uColorMat[${VOL_MAX_CAMS}];
uniform vec4 uDepthIntr[${VOL_MAX_CAMS}];
uniform vec4 uDepthDist0[${VOL_MAX_CAMS}];
uniform vec4 uDepthDist1[${VOL_MAX_CAMS}];
uniform vec4 uDepthMeta[${VOL_MAX_CAMS}];
uniform float uHasNormal[${VOL_MAX_CAMS}];

layout(location = 0) out vec4 fragColor;
layout(location = 1) out vec4 fragColorCol;

void main() {
  ivec2 xy = ivec2(gl_FragCoord.xy);
  int ix = xy.x;
  int iy = xy.y;
  int iz = uSliceZ;
  if (ix <= 0 || ix >= uCanonDim.x - 1 ||
      iy <= 0 || iy >= uCanonDim.y - 1 ||
      iz <= 0 || iz >= uCanonDim.z - 1) {
    fragColor = vec4(1.0, 0.0, 0.0, 1.0);
    fragColorCol = vec4(0.0);
    return;
  }

  vec2 prevSdf = (uHasPrevCanon > 0.5)
    ? texelFetch(uPrevCanonSdf, ivec3(ix, iy, iz), 0).rg
    : vec2(1.0, 0.0);
  vec4 prevCol = (uHasPrevCanon > 0.5)
    ? texelFetch(uPrevCanonCol, ivec3(ix, iy, iz), 0)
    : vec4(0.0);

  vec3 frac = vec3(
    float(ix) / float(max(uCanonDim.x - 1, 1)),
    float(iy) / float(max(uCanonDim.y - 1, 1)),
    float(iz) / float(max(uCanonDim.z - 1, 1))
  );
  vec3 pCanon = mix(uCanonBoxMin, uCanonBoxMax, frac);
  float boneW = 0.0;
  vec3 pLive = warpByBones(pCanon, uCanonBoneA, uCanonBoneB, uFwdBoneMats, boneW);
  if (boneW < 0.012) {
    fragColor = vec4(1.0, 0.0, 0.0, 1.0);
    fragColorCol = vec4(0.0);
    return;
  }

  float tsdfSum = 0.0;
  float wSum = 0.0;
  vec3 colLinSum = vec3(0.0);
  float colWSum = 0.0;
  float bestColCos = 0.0;
  int strongAirCnt = 0;

  for (int i = 0; i < ${VOL_MAX_CAMS}; i++) {
    if (i >= uCamCount) break;
    vec3 pOpt = uR_w2g[i] * pLive + uT_w2g[i];
    if (pOpt.z <= 0.25) continue;

    vec4 dm = uDepthMeta[i];
    vec3 uvz = projectToDepthGrid(pOpt, uDepthIntr[i], uDepthDist0[i], uDepthDist1[i], dm.zw);
    if (uvz.x < 2.0 || uvz.x > dm.x - 3.0 || uvz.y < 2.0 || uvz.y > dm.y - 3.0) {
      continue;
    }

    ivec2 maxIj = ivec2(int(dm.x) - 1, int(dm.y) - 1);
    ivec2 cIj = clamp(ivec2(floor(uvz.xy + 0.5)), ivec2(0), maxIj);
    vec4 dC = fetchCamDepth(i, cIj);
    bool hasD = (dC.a >= 0.5 && dC.r >= 200.0);
    if (!hasD) {
      // Check wide +-4 px empty air to gradually decay genuinely vacated voxels.
      ivec2 o4[4] = ivec2[4](ivec2(4, 0), ivec2(-4, 0), ivec2(0, 4), ivec2(0, -4));
      bool anyFg = false;
      for (int k = 0; k < 4; k++) {
        vec4 dN = fetchCamDepth(i, clamp(cIj + o4[k], ivec2(0), maxIj));
        if (dN.a >= 0.5 && dN.r >= 200.0) { anyFg = true; break; }
      }
      if (!anyFg) strongAirCnt++;
      continue;
    }

    float dObs = dC.r * 0.001;
    float sd = dObs - uvz.z;
    if (sd > uTruncM * 1.55) {
      strongAirCnt++;
      continue;
    }

    float cosInc = 0.80;
    float borderW = 1.0;
    if (uHasNormal[i] > 0.5) {
      vec4 nC = fetchCamNormal(i, cIj);
      vec3 nOpt = safeNormalize(nC.xyz, vec3(0.0, 0.0, -1.0));
      vec3 toCamOpt = safeNormalize(-pOpt, vec3(0.0, 0.0, -1.0));
      cosInc = clamp(dot(nOpt, toCamOpt), 0.05, 1.0);
      borderW = clamp(nC.a, 0.0, 1.0);
    }

    // Fuse ONLY confident head-on, interior live observations into canonical memory
    // (borderW >= 0.70, cosInc >= 0.46) so grazing sleeve edges never leave crumbs.
    if (abs(sd) <= uTruncM * 0.90 && cosInc >= 0.46 && borderW >= 0.70) {
      float wCam = cosInc * cosInc * borderW;
      tsdfSum += clamp(sd / uTruncM, -1.0, 1.0) * wCam;
      wSum += wCam;

      if (abs(sd) <= min(uTruncM * 0.75, 0.026) && cosInc >= 0.50) {
        bool hasCol = false;
        vec3 srgb = sampleCamSrgb(i, pOpt, uvz.xy, maxIj, true, hasCol);
        if (hasCol) {
          vec3 rawLin = srgbToLinear(clamp(srgb, vec3(0.0), vec3(1.0)));
          vec3 lin = max(uColorMat[i] * rawLin, vec3(0.0));
          float wCol = pow(cosInc, 4.0) * exp(-abs(sd) * 45.0) * borderW;
          colLinSum += lin * wCol;
          colWSum += wCol;
          bestColCos = max(bestColCos, cosInc);
        }
      }
    }
  }

  float outS = prevSdf.r;
  float outW = prevSdf.g;
  if (wSum > 0.01) {
    float obsS = tsdfSum / wSum;
    float obsW = min(wSum * 1.4, 2.5);
    float baseW = (outW > 0.05 && abs(obsS - outS) < 0.75) ? (outW * 0.96) : (outW * 0.35);
    outW = min(baseW + obsW, 14.0);
    outS = (outS * baseW + obsS * obsW) / max(outW, 1e-4);
  } else if (strongAirCnt >= 2 && outW > 0.0) {
    // Decay vacated canonical space cleanly so outfit/limb changes self-heal.
    outW *= 0.84;
    if (outW < 0.12) {
      outS = 1.0;
      outW = 0.0;
    }
  }

  vec4 outC = prevCol;
  if (colWSum > 1e-4) {
    vec3 obsSrgb = linearToSrgb(clamp(colLinSum / colWSum, vec3(0.0), vec3(1.0)));
    float obsQual = clamp((bestColCos - 0.32) / 0.62, 0.18, 1.0);
    if (outC.a < 0.05) {
      outC = vec4(obsSrgb, obsQual);
    } else if (obsQual >= outC.a * 0.82) {
      // Refresh smoothly when seen at comparable or better head-on angle.
      outC = vec4(mix(outC.rgb, obsSrgb, 0.36), max(outC.a * 0.99, obsQual));
    }
  } else if (strongAirCnt >= 2 && outC.a > 0.0) {
    outC.a *= 0.84;
  }

  fragColor = vec4(outS, outW, 0.0, 1.0);
  fragColorCol = outC;
}
`;

// Pass 1: Build slice z of the 176x256x176 Visual-Hull + Bone-Warped Temporal
// TSDF + Canonical 4D Blind-Spot Geometry Patching.
// Output RG16F: R = SDF in [-1, +1] (<0 inside body, >0 air), G = hasDirectTsdf (0 or 1).
export const VOL_BUILD_FS = `${HEADER}
${COMMON_MATH}
${PROJ_DEPTH_GLSL}
${DEPTH_SAMPLER_SWITCH_GLSL}
${NORMAL_SAMPLER_SWITCH_GLSL}
${SKIN_WARP_GLSL}

uniform sampler3D uPrevVol;
uniform sampler3D uCanonSdfVol;
uniform float uHasPrevVol;
uniform float uHasStepWarp;
uniform float uHasCanonVol;
uniform vec3 uPrevBoxMin;
uniform vec3 uPrevBoxMax;
uniform vec3 uCanonBoxMin;
uniform vec3 uCanonBoxMax;
uniform vec3 uCanonInvDim;

uniform vec4 uLiveBoneA[${WARP_NUM_BONES}];
uniform vec4 uLiveBoneB[${WARP_NUM_BONES}];
uniform mat4 uStepBackMats[${WARP_NUM_BONES}];
uniform mat4 uInvBoneMats[${WARP_NUM_BONES}];

uniform int uCamCount;
uniform int uSliceZ;
uniform ivec3 uVolDim;
uniform vec3 uBoxMin;
uniform vec3 uBoxMax;
uniform float uTruncM;
uniform float uBridgeDepthM;
uniform float uThinCapM;
uniform float uMotionFactor;

uniform mat3 uR_w2g[${VOL_MAX_CAMS}];
uniform vec3 uT_w2g[${VOL_MAX_CAMS}];
uniform vec4 uDepthIntr[${VOL_MAX_CAMS}];
uniform vec4 uDepthDist0[${VOL_MAX_CAMS}];
uniform vec4 uDepthDist1[${VOL_MAX_CAMS}];
uniform vec4 uDepthMeta[${VOL_MAX_CAMS}]; // (gridW, gridH, stepU, stepV)
uniform float uHasNormal[${VOL_MAX_CAMS}];
uniform float uCamFresh[${VOL_MAX_CAMS}];

out vec4 fragColor;

void main() {
  ivec2 xy = ivec2(gl_FragCoord.xy);
  int ix = xy.x;
  int iy = xy.y;
  int iz = uSliceZ;
  // Keep outer voxel shell strictly outside (+1.0) so volume is guaranteed closed.
  if (ix <= 0 || ix >= uVolDim.x - 1 ||
      iy <= 0 || iy >= uVolDim.y - 1 ||
      iz <= 0 || iz >= uVolDim.z - 1) {
    fragColor = vec4(1.0, 0.0, 0.0, 1.0);
    return;
  }

  vec3 frac = vec3(
    float(ix) / float(max(uVolDim.x - 1, 1)),
    float(iy) / float(max(uVolDim.y - 1, 1)),
    float(iz) / float(max(uVolDim.z - 1, 1))
  );
  vec3 pWorld = mix(uBoxMin, uBoxMax, frac);

  int fovCnt = 0;
  int outOfFov = 0;
  int obsCnt = 0;
  int behindCnt = 0;
  int strongCarveCnt = 0;
  int softCarveCnt = 0;
  int emptyNearCnt = 0;
  int emptyAirCnt = 0;
  float tsdfSum = 0.0;
  float wSum = 0.0;
  float domTsdfSum = 0.0;
  float domWSum = 0.0;
  float minSd = 10.0;
  float maxSd = -10.0;
  float maxObsCos = 0.0;
  float maxObsBorder = 0.0;
  float minBehind = 10.0;
  // Stage 7B thin-shell-safe asymmetric back-wall truncation:
  // Full +uTruncM approach in front of surfaces, tight <= 18 mm behind surfaces
  // so back cameras never punch negative TSDF slabs through 15-30 mm hands/fingers.
  float negTruncM = min(uTruncM * 0.42, 0.018);

  for (int i = 0; i < ${VOL_MAX_CAMS}; i++) {
    if (i >= uCamCount) break;
    vec3 pOpt = uR_w2g[i] * pWorld + uT_w2g[i];
    if (pOpt.z <= 0.25) {
      outOfFov++;
      continue;
    }

    vec4 dm = uDepthMeta[i];
    vec3 uvz = projectToDepthGrid(pOpt, uDepthIntr[i], uDepthDist0[i], uDepthDist1[i], dm.zw);
    if (uvz.x < 2.0 || uvz.x > dm.x - 3.0 || uvz.y < 2.0 || uvz.y > dm.y - 3.0) {
      outOfFov++;
      continue;
    }
    fovCnt++;

    ivec2 maxIj = ivec2(int(dm.x) - 1, int(dm.y) - 1);
    ivec2 cIj = clamp(ivec2(floor(uvz.xy + 0.5)), ivec2(0), maxIj);
    vec4 dC = fetchCamDepth(i, cIj);
    float dNear = (dC.a >= 0.5 && dC.r >= 200.0) ? (dC.r * 0.001) : 0.0;

    // Never early-break on empty pixels: distinguish genuine internal IR
    // dropouts (bracketed on OPPOSITE sides +-4 px) from true open air right
    // beside fingers, hands, or wrists so phantom back-camera extrusions carve
    // cleanly within ~5 mm of finger silhouettes without punching torso holes.
    // When surrounded on all 4 cardinal sides (N, S, E, W) by a continuous
    // surface within 4.5 cm (dark fleece/hair ToF dropout patch), synthesize
    // a conservative bridged surface depth at ZERO extra texture taps!
    if (dNear < 0.15) {
      bool anyNear = false;
      for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
          if (dx == 0 && dy == 0) continue;
          ivec2 nb = clamp(cIj + ivec2(dx, dy), ivec2(0), maxIj);
          vec4 dN = fetchCamDepth(i, nb);
          if (dN.a >= 0.5 && dN.r >= 200.0) {
            anyNear = true;
            break;
          }
        }
        if (anyNear) break;
      }
      if (!anyNear) {
        emptyNearCnt++;
        vec4 dPx = fetchCamDepth(i, clamp(cIj + ivec2( 4,  0), ivec2(0), maxIj));
        vec4 dNx = fetchCamDepth(i, clamp(cIj + ivec2(-4,  0), ivec2(0), maxIj));
        vec4 dPy = fetchCamDepth(i, clamp(cIj + ivec2( 0,  4), ivec2(0), maxIj));
        vec4 dNy = fetchCamDepth(i, clamp(cIj + ivec2( 0, -4), ivec2(0), maxIj));
        bool hPx = (dPx.a >= 0.5 && dPx.r >= 200.0);
        bool hNx = (dNx.a >= 0.5 && dNx.r >= 200.0);
        bool hPy = (dPy.a >= 0.5 && dPy.r >= 200.0);
        bool hNy = (dNy.a >= 0.5 && dNy.r >= 200.0);
        bool isInternalHole = (hPx && hNx) || (hPy && hNy);
        if (!isInternalHole) {
          emptyAirCnt++;
        } else if (hPx && hNx && hPy && hNy) {
          float zPx = dPx.r * 0.001;
          float zNx = dNx.r * 0.001;
          float zPy = dPy.r * 0.001;
          float zNy = dNy.r * 0.001;
          float zMn = min(min(zPx, zNx), min(zPy, zNy));
          float zMx = max(max(zPx, zNx), max(zPy, zNy));
          if (zMx - zMn <= 0.055) {
            float dBr = 0.25 * (zPx + zNx + zPy + zNy);
            float sdBr = dBr - uvz.z;
            if (sdBr >= -negTruncM && sdBr <= uTruncM) {
              minSd = min(minSd, sdBr);
              maxSd = max(maxSd, sdBr);
              float sNorm = (sdBr >= 0.0) ? clamp(sdBr / uTruncM, 0.0, 1.0) : clamp(sdBr / negTruncM, -1.0, 0.0);
              float bandFade = (sdBr >= 0.0) ? smoothstep(1.0, 0.42, sNorm) : smoothstep(-1.0, -0.35, sNorm);
              float freshW = clamp(uCamFresh[i], 0.10, 1.0);
              float wBr = 0.35 * max(bandFade, 0.02) * freshW;
              tsdfSum += sNorm * wBr;
              wSum += wBr;
              obsCnt++;
              maxObsCos = max(maxObsCos, 0.60);
              maxObsBorder = max(maxObsBorder, 0.65);
            } else if (sdBr < -negTruncM) {
              behindCnt++;
              minBehind = min(minBehind, -sdBr);
            }
          }
        }
      }
      continue;
    }

    // Sub-pixel bilinear depth interpolation when 2x2 neighborhood is continuous (<= 30 mm).
    ivec2 b0 = clamp(ivec2(floor(uvz.xy)), ivec2(0), maxIj - ivec2(1));
    vec2 f = clamp(uvz.xy - vec2(b0), vec2(0.0), vec2(1.0));
    vec4 s00 = fetchCamDepth(i, b0);
    vec4 s10 = fetchCamDepth(i, b0 + ivec2(1, 0));
    vec4 s01 = fetchCamDepth(i, b0 + ivec2(0, 1));
    vec4 s11 = fetchCamDepth(i, b0 + ivec2(1, 1));
    float dObs = dNear;
    if (s00.a >= 0.5 && s10.a >= 0.5 && s01.a >= 0.5 && s11.a >= 0.5 &&
        s00.r >= 200.0 && s10.r >= 200.0 && s01.r >= 200.0 && s11.r >= 200.0) {
      float z00 = s00.r * 0.001;
      float z10 = s10.r * 0.001;
      float z01 = s01.r * 0.001;
      float z11 = s11.r * 0.001;
      float zMin = min(min(z00, z10), min(z01, z11));
      float zMax = max(max(z00, z10), max(z01, z11));
      if (zMax - zMin <= 0.03) {
        dObs = mix(mix(z00, z10, f.x), mix(z01, z11, f.x), f.y);
      }
    }

    float cosInc = 0.85;
    float borderW = 1.0;
    if (uHasNormal[i] > 0.5) {
      vec4 nC = fetchCamNormal(i, cIj);
      vec3 nOpt = safeNormalize(nC.xyz, vec3(0.0, 0.0, -1.0));
      vec3 toCamOpt = safeNormalize(-pOpt, vec3(0.0, 0.0, -1.0));
      cosInc = clamp(dot(nOpt, toCamOpt), 0.10, 1.0);
      borderW = mix(0.25, 1.0, clamp(nC.a, 0.0, 1.0));
    }

    float sd = dObs - uvz.z;
    if (sd > uTruncM) {
      if (sd > uTruncM * 1.25 && borderW >= 0.48 && cosInc >= 0.25) {
        strongCarveCnt++;
      } else {
        softCarveCnt++;
      }
    } else if (sd >= -negTruncM) {
      // Smooth continuous truncation window (bandFade -> 0.02 at +-truncation)
      // eliminates hard 15 mm step craters when cameras disagree across arms/hands,
      // while cos^4 * borderW^2 dominant weighting locks sharp hand geometry.
      minSd = min(minSd, sd);
      maxSd = max(maxSd, sd);
      float sNorm = (sd >= 0.0) ? clamp(sd / uTruncM, 0.0, 1.0) : clamp(sd / negTruncM, -1.0, 0.0);
      float bandFade = (sd >= 0.0) ? smoothstep(1.0, 0.42, sNorm) : smoothstep(-1.0, -0.35, sNorm);
      float wBand = max(bandFade, 0.02);
      float freshW = clamp(uCamFresh[i], 0.10, 1.0);
      float wCam = cosInc * cosInc * borderW * wBand * freshW;
      tsdfSum += sNorm * wCam;
      wSum += wCam;
      float wDom = wCam * cosInc * cosInc * borderW * freshW / (abs(sNorm) + 0.25);
      domTsdfSum += sNorm * wDom;
      domWSum += wDom;
      obsCnt++;
      maxObsCos = max(maxObsCos, cosInc);
      maxObsBorder = max(maxObsBorder, borderW);
    } else {
      behindCnt++;
      minBehind = min(minBehind, -sd);
    }
  }

  float sdf = 1.0;
  float hasTsdf = 0.0;
  float rawAvgSdf = (wSum > 0.002) ? (tsdfSum / wSum) : 1.0;
  bool solidCore = (strongCarveCnt == 0 && emptyAirCnt == 0 && outOfFov == 0 &&
                    behindCnt >= 2 && minBehind < min(uBridgeDepthM * 0.65, 0.18));
  bool carvedDirect = !solidCore && (
    (strongCarveCnt >= 1 && obsCnt == 1 && (maxObsCos < 0.56 || maxObsBorder < 0.52 || rawAvgSdf < -0.18)) ||
    (emptyAirCnt >= 2 && obsCnt == 1 && (rawAvgSdf < -0.12 || maxObsCos < 0.72 || maxObsBorder < 0.75 || uMotionFactor < 0.45)) ||
    (emptyAirCnt >= 1 && obsCnt == 1 && behindCnt == 0 && (uCamCount <= 2 || rawAvgSdf < -0.22 || maxObsBorder < 0.44 || maxObsCos < 0.44))
  );
  bool carved = carvedDirect || (!solidCore && wSum <= 0.002 && (strongCarveCnt > 0 || softCarveCnt > 0 || emptyAirCnt > 0));

  if (wSum > 0.002 && !carvedDirect) {
    float avgSdf = rawAvgSdf;
    if (obsCnt >= 2 && domWSum > 1e-4) {
      // Local disagreement arbitration activates whenever shells disagree > 10 mm
      // (even when torso is still and only hands/arms move!), preventing split knuckles.
      float disagree = maxSd - minSd;
      float arb = smoothstep(0.010, 0.028, disagree) * (0.72 + 0.28 * uMotionFactor);
      sdf = mix(avgSdf, domTsdfSum / domWSum, arb);
    } else {
      sdf = avgSdf;
    }
    hasTsdf = 1.0;
  } else if (strongCarveCnt == 0 && softCarveCnt == 0) {
    // 1. Multi-camera visual-hull interior (ONLY deep-bridged when all active
    // cameras cover the voxel so frustum edges never extrude leg wedges).
    if (outOfFov == 0 && emptyNearCnt == 0 && behindCnt >= 2 && minBehind < uBridgeDepthM) {
      sdf = -1.0;
    } else if (outOfFov == 0 && emptyAirCnt == 0 && emptyNearCnt == 1 && behindCnt >= 2 && minBehind < uBridgeDepthM * 0.55) {
      sdf = -0.85;
    } else if (outOfFov > 0 && emptyNearCnt == 0 && behindCnt >= 2 && minBehind < min(uThinCapM, 0.028)) {
      sdf = -0.65;
    }

    // 2. Stage 3 Fusion4D Canonical 4D Geometry Union:
    // ONLY adds confident SOLID interior (cSdf.g >= 1.6, cSdf.r < 0.0) strictly
    // where NO live camera sees empty air (emptyNearCnt == 0) and motion is not
    // fast enough to outrun bone warp, sealing frustum cutoffs & blind spots
    // cleanly without trailing halos behind moving arms.
    if (uHasCanonVol > 0.5 && uMotionFactor < 0.65 && emptyNearCnt == 0 && (outOfFov > 0 || behindCnt >= 2)) {
      float cw = 0.0;
      vec3 pCanon = warpByBones(pWorld, uLiveBoneA, uLiveBoneB, uInvBoneMats, cw);
      if (cw > 0.14) {
        vec3 cFrac = (pCanon - uCanonBoxMin) / max(uCanonBoxMax - uCanonBoxMin, vec3(1e-4));
        if (cFrac.x > 0.02 && cFrac.x < 0.98 &&
            cFrac.y > 0.02 && cFrac.y < 0.98 &&
            cFrac.z > 0.02 && cFrac.z < 0.98) {
          vec3 cUvw = cFrac * (1.0 - uCanonInvDim) + 0.5 * uCanonInvDim;
          vec2 cSdf = texture(uCanonSdfVol, cUvw).rg;
          if (cSdf.g >= 1.6 && cSdf.r < 0.0) {
            sdf = min(sdf, clamp(cSdf.r, -1.0, 0.0));
          }
        }
      }
    }
  } else if (solidCore && softCarveCnt == 1) {
    // Solid-body core protection: a single grazing camera's 5-8 mm depth jitter
    // past truncation must never punch a see-through spine/shoulder slit when
    // >= 2 sibling cameras confirm solid interior and zero cameras see open air.
    sdf = -0.70;
  }

  // Bone-warped motion-gated temporal TSDF accumulation (Fusion4D):
  // Warps previous live TSDF forward along the 10-bone skeleton so ToF noise
  // averages out smoothly even while turning or moving limbs, while snapping
  // instantaneously whenever real surface motion exceeds the warp.
  if (uHasPrevVol > 0.5) {
    vec3 pPrev = pWorld;
    if (uHasStepWarp > 0.5) {
      float sw = 0.0;
      pPrev = warpByBones(pWorld, uLiveBoneA, uLiveBoneB, uStepBackMats, sw);
    }
    vec3 prevFrac = (pPrev - uPrevBoxMin) / max(uPrevBoxMax - uPrevBoxMin, vec3(1e-4));
    if (prevFrac.x > 0.01 && prevFrac.x < 0.99 &&
        prevFrac.y > 0.01 && prevFrac.y < 0.99 &&
        prevFrac.z > 0.01 && prevFrac.z < 0.99) {
      vec3 invD = 1.0 / vec3(uVolDim);
      vec3 prevUvw = prevFrac * (1.0 - invD) + 0.5 * invD;
      vec2 prev = texture(uPrevVol, prevUvw).rg;
      float diff = abs(sdf - prev.r);
      bool crossingSignFlip = (carved && prev.r < 0.05) || (sdf < -0.5 && prev.r > 0.5);
      float maxKeep = (uHasStepWarp > 0.5) ? 0.44 : 0.24;
      float diffLim = (uHasStepWarp > 0.5) ? 0.48 : 0.28;
      if (!crossingSignFlip && diff < diffLim) {
        float keepPrev = mix(maxKeep, 0.0, uMotionFactor) * smoothstep(diffLim, 0.05, diff);
        sdf = mix(sdf, prev.r, keepPrev);
      }
    }
  }

  fragColor = vec4(sdf, hasTsdf, 0.0, 1.0);
}
`;

// Pass 2: Curvature-preserving 8-tap 3x3x3 trilinear smooth on the 3D volume.
// Smooths blind-spot visual-hull transitions strongly (0.90) while gently
// denoising directly-observed surfaces with SDF-range weighting (0.28) so sharp
// features (fingers, glasses, nose tip, cloth folds) stay crisp.
export const VOL_SMOOTH_FS = `${HEADER}
uniform sampler3D uSrcVol;
uniform int uSliceZ;
uniform ivec3 uVolDim;

out vec4 fragColor;

void main() {
  ivec2 xy = ivec2(gl_FragCoord.xy);
  int ix = xy.x;
  int iy = xy.y;
  int iz = uSliceZ;
  if (ix <= 0 || ix >= uVolDim.x - 1 ||
      iy <= 0 || iy >= uVolDim.y - 1 ||
      iz <= 0 || iz >= uVolDim.z - 1) {
    fragColor = vec4(1.0, 0.0, 0.0, 1.0);
    return;
  }

  vec3 invD = 1.0 / vec3(uVolDim);
  vec3 uvw = (vec3(float(ix), float(iy), float(iz)) + 0.5) * invD;
  vec2 center = texture(uSrcVol, uvw).rg;
  // Direct live surfaces use tight +-0.5 voxel bilateral smooth (keeps face,
  // glasses & fingers crisp); blind-spot visual-hull voxels use wider +-1.35
  // voxel trilinear smooth (exact same 8 taps, 0 ms extra cost!) to erase
  // binary voxel-slice terraces and melt hull-to-live seams organically.
  vec3 h = ((center.g > 0.5) ? 0.5 : 1.35) * invD;

  float s0 = texture(uSrcVol, uvw + vec3(-h.x, -h.y, -h.z)).r;
  float s1 = texture(uSrcVol, uvw + vec3( h.x, -h.y, -h.z)).r;
  float s2 = texture(uSrcVol, uvw + vec3(-h.x,  h.y, -h.z)).r;
  float s3 = texture(uSrcVol, uvw + vec3( h.x,  h.y, -h.z)).r;
  float s4 = texture(uSrcVol, uvw + vec3(-h.x, -h.y,  h.z)).r;
  float s5 = texture(uSrcVol, uvw + vec3( h.x, -h.y,  h.z)).r;
  float s6 = texture(uSrcVol, uvw + vec3(-h.x,  h.y,  h.z)).r;
  float s7 = texture(uSrcVol, uvw + vec3( h.x,  h.y,  h.z)).r;

  if (center.g > 0.5) {
    float c = center.r;
    // Stage 7 zero-tap floating-crumb suppression: dissolve isolated 1-2 voxel
    // flying-pixel flecks surrounded by empty air without eroding solid fingers.
    float airCnt = step(0.28, s0) + step(0.28, s1) + step(0.28, s2) + step(0.28, s3)
                 + step(0.28, s4) + step(0.28, s5) + step(0.28, s6) + step(0.28, s7);
    if (c < 0.0 && (airCnt >= 7.0 || (c > -0.32 && airCnt >= 6.0))) {
      float avgAir = (s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7) * 0.125;
      fragColor = vec4(mix(c, max(avgAir, 0.45), 0.85), center.g, 0.0, 1.0);
      return;
    }
    float w0 = exp(-pow(s0 - c, 2.0) * 1.4);
    float w1 = exp(-pow(s1 - c, 2.0) * 1.4);
    float w2 = exp(-pow(s2 - c, 2.0) * 1.4);
    float w3 = exp(-pow(s3 - c, 2.0) * 1.4);
    float w4 = exp(-pow(s4 - c, 2.0) * 1.4);
    float w5 = exp(-pow(s5 - c, 2.0) * 1.4);
    float w6 = exp(-pow(s6 - c, 2.0) * 1.4);
    float w7 = exp(-pow(s7 - c, 2.0) * 1.4);
    float wSum = w0 + w1 + w2 + w3 + w4 + w5 + w6 + w7;
    float sm = (s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3 + s4 * w4 + s5 * w5 + s6 * w6 + s7 * w7) / max(wSum, 1e-4);
    fragColor = vec4(mix(c, sm, 0.42), center.g, 0.0, 1.0);
  } else {
    float sm = (s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7) * 0.125;
    fragColor = vec4(mix(center.r, sm, 0.95), center.g, 0.0, 1.0);
  }
}
`;

// Pass 3: Exact 4x4x4 Min-SDF reduction into 32x52x32 R16F coarse skip grid.
// Allows rays to leap across empty space without ever skipping thin fingers.
export const VOL_COARSE_FS = `${HEADER}
uniform sampler3D uFineVol;
uniform int uSliceZ;
uniform ivec3 uFineDim;

out vec4 fragColor;

void main() {
  ivec2 xy = ivec2(gl_FragCoord.xy);
  ivec3 base = ivec3(xy.x * ${COARSE_DIV}, xy.y * ${COARSE_DIV}, uSliceZ * ${COARSE_DIV});
  ivec3 maxC = uFineDim - ivec3(1);
  float minSdf = 1.0;
  for (int dz = 0; dz < ${COARSE_DIV}; dz++) {
    for (int dy = 0; dy < ${COARSE_DIV}; dy++) {
      for (int dx = 0; dx < ${COARSE_DIV}; dx++) {
        ivec3 c = min(base + ivec3(dx, dy, dz), maxC);
        float s = texelFetch(uFineVol, c, 0).r;
        minSdf = min(minSdf, s);
      }
    }
  }
  fragColor = vec4(minSdf, 0.0, 0.0, 1.0);
}
`;

// Pass 4: Coarse-skipped sub-voxel 3D SDF raymarch + overlap 3x3 color matrix
// + hybrid 640x576 live ToF normal injection + 4D canonical blind-spot color
// memory + 1536P micro-normals + GGX sheen.
export const VOL_RAYMARCH_FS = `${HEADER}
${COMMON_MATH}
${LIGHTING_GLSL}
${DIRECT_OUT_GLSL}
${COLOR_MODE_GLSL}
${PROJ_DEPTH_GLSL}
${DEPTH_SAMPLER_SWITCH_GLSL}
${NORMAL_SAMPLER_SWITCH_GLSL}
${COLOR_SAMPLER_SWITCH_GLSL}
${SAMPLE_CAM_SRGB_GLSL}
${SKIN_WARP_GLSL}

uniform sampler3D uSdfVol;
uniform sampler3D uCoarseVol;
uniform sampler3D uCanonColVol;
uniform float uHasCanonCol;
uniform vec3 uCanonBoxMin;
uniform vec3 uCanonBoxMax;
uniform vec3 uCanonInvDim;
uniform vec4 uLiveBoneA[${WARP_NUM_BONES}];
uniform vec4 uLiveBoneB[${WARP_NUM_BONES}];
uniform mat4 uInvBoneMats[${WARP_NUM_BONES}];

uniform int uCamCount;
uniform vec2 uViewportOrigin;
uniform vec2 uViewport;
uniform mat4 uViewProj;
uniform mat4 uInvViewProj;
uniform vec3 uCamPos;
uniform vec3 uBoxMin;
uniform vec3 uBoxMax;
uniform vec3 uVolInvDim;
uniform ivec3 uCoarseDim;
uniform float uFineStepM;
uniform float uCoarseStepM;
uniform float uTruncM;
uniform float uMotionFactor;
uniform int uColorMode;
uniform vec2 uDepthRangeM;

uniform mat3 uR_w2g[${VOL_MAX_CAMS}];
uniform vec3 uT_w2g[${VOL_MAX_CAMS}];
uniform mat3 uR_g2w[${VOL_MAX_CAMS}];
uniform vec3 uSensorPos[${VOL_MAX_CAMS}];
uniform vec3 uSensorCol[${VOL_MAX_CAMS}];
uniform mat3 uColorMat[${VOL_MAX_CAMS}];
uniform float uHasNormal[${VOL_MAX_CAMS}];
uniform float uCamFresh[${VOL_MAX_CAMS}];
uniform vec4 uDepthIntr[${VOL_MAX_CAMS}];
uniform vec4 uDepthDist0[${VOL_MAX_CAMS}];
uniform vec4 uDepthDist1[${VOL_MAX_CAMS}];
uniform vec4 uDepthMeta[${VOL_MAX_CAMS}]; // (gridW, gridH, stepU, stepV)

out vec4 fragColor;

float sampleSdf(vec3 pWorld) {
  vec3 frac = (pWorld - uBoxMin) / max(uBoxMax - uBoxMin, vec3(1e-4));
  vec3 uvw = (frac * (1.0 - uVolInvDim)) + 0.5 * uVolInvDim;
  return texture(uSdfVol, uvw).r;
}

float sampleCoarseMin(vec3 pWorld) {
  vec3 frac = clamp((pWorld - uBoxMin) / max(uBoxMax - uBoxMin, vec3(1e-4)), vec3(0.0), vec3(0.9999));
  ivec3 cij = clamp(ivec3(frac * vec3(uCoarseDim)), ivec3(0), uCoarseDim - ivec3(1));
  return texelFetch(uCoarseVol, cij, 0).r;
}

void main() {
  vec2 ndc = ((gl_FragCoord.xy - uViewportOrigin) / max(uViewport, vec2(1.0))) * 2.0 - 1.0;
  vec4 pNearH = uInvViewProj * vec4(ndc, -1.0, 1.0);
  vec4 pFarH = uInvViewProj * vec4(ndc, 1.0, 1.0);
  float nw = (pNearH.w >= 0.0) ? max(pNearH.w, 1e-6) : min(pNearH.w, -1e-6);
  float fw = (pFarH.w >= 0.0) ? max(pFarH.w, 1e-6) : min(pFarH.w, -1e-6);
  vec3 ro = pNearH.xyz / nw;
  vec3 pFar = pFarH.xyz / fw;
  vec3 rd = safeNormalize(pFar - ro, vec3(0.0, 0.0, -1.0));
  // Stage 6: Exact screen-space pixel cone angle (radians/px) computed in
  // uniform control flow BEFORE any discard, works on any FOV/res/WebXR eye.
  float coneTan = clamp(0.5 * (length(dFdx(rd)) + length(dFdy(rd))), 0.00025, 0.006);

  // Fast Ray-AABB intersection (discards ~80% of screen pixels immediately).
  vec3 safeRd = vec3(
    abs(rd.x) < 1e-6 ? 1e-6 : rd.x,
    abs(rd.y) < 1e-6 ? 1e-6 : rd.y,
    abs(rd.z) < 1e-6 ? 1e-6 : rd.z
  );
  vec3 invRd = 1.0 / safeRd;
  vec3 t1 = (uBoxMin - ro) * invRd;
  vec3 t2 = (uBoxMax - ro) * invRd;
  vec3 tMinV = min(t1, t2);
  vec3 tMaxV = max(t1, t2);
  float tMin = max(max(tMinV.x, max(tMinV.y, tMinV.z)), 0.05);
  float tMax = min(tMaxV.x, min(tMaxV.y, tMaxV.z));
  if (tMax <= tMin) discard;

  // Coarse empty-space skipping + ultra-fine sub-voxel march + 5-step bisection
  // + zero-extra-tap minimum-SDF tracking for Stage 6 Eikonal Silhouette AA.
  float tCur = tMin;
  float tPrev = tMin;
  bool hasPrev = false;
  bool hit = false;
  float tHit = tMin;
  float minSdf = 1e6;
  float tGraze = tMin;

  for (int stepIdx = 0; stepIdx < 220; stepIdx++) {
    if (tCur > tMax) break;
    vec3 pCur = ro + rd * tCur;
    float cMin = sampleCoarseMin(pCur);
    if (cMin > 0.30) {
      tPrev = tCur;
      hasPrev = false;
      tCur += uCoarseStepM;
      continue;
    }
    float sCur = sampleSdf(pCur);
    if (sCur <= 0.0) {
      if (hasPrev) {
        float tLo = tPrev;
        float tHi = tCur;
        for (int bi = 0; bi < 5; bi++) {
          float tm = 0.5 * (tLo + tHi);
          if (sampleSdf(ro + rd * tm) > 0.0) tLo = tm;
          else tHi = tm;
        }
        tHit = 0.5 * (tLo + tHi);
      } else {
        tHit = tCur;
      }
      hit = true;
      break;
    }
    if (sCur < minSdf) {
      minSdf = sCur;
      tGraze = tCur;
    }
    tPrev = tCur;
    hasPrev = true;
    tCur += (sCur > 0.45) ? (uFineStepM * 1.7) : uFineStepM;
  }

  float aaAlpha = 1.0;
  float grazeDistM = 0.0;
  float sBest = 0.0;
  if (!hit) {
    // Reject open-air rays immediately (0 extra taps on ~98% of background).
    if (minSdf >= 0.78) discard;
    // Parabolic sub-step refinement of closest grazing approach along the ray
    // (runs ONLY on the narrow ~1.5% silhouette fringe band).
    float halfSt = uFineStepM * 0.5;
    float tA = clamp(tGraze - halfSt, tMin, tMax);
    float tB = clamp(tGraze + halfSt, tMin, tMax);
    float sA = sampleSdf(ro + rd * tA);
    float sB = sampleSdf(ro + rd * tB);
    float tBest = tGraze;
    sBest = minSdf;
    float denomQ = sA - 2.0 * minSdf + sB;
    if (denomQ > 1e-4) {
      float delta = clamp(0.5 * (sA - sB) / denomQ, -0.95, 0.95);
      tBest = clamp(tGraze + delta * halfSt, tMin, tMax);
      sBest = sampleSdf(ro + rd * tBest);
    } else {
      if (sA < sBest) { sBest = sA; tBest = tA; }
      if (sB < sBest) { sBest = sB; tBest = tB; }
    }
    if (sBest <= 0.0) {
      hit = true;
      sBest = 0.0;
    }
    tHit = tBest;
  }

  vec3 pHit = ro + rd * tHit;

  // Outward SDF gradient via 6 hardware trilinear taps (gives BOTH unit normal N
  // AND exact local Eikonal slope |grad(s)| in SDF-units/meter for free!).
  vec3 eps = max((uBoxMax - uBoxMin) * uVolInvDim, vec3(0.0055));
  vec3 gradRaw = vec3(
    sampleSdf(pHit + vec3(eps.x, 0.0, 0.0)) - sampleSdf(pHit - vec3(eps.x, 0.0, 0.0)),
    sampleSdf(pHit + vec3(0.0, eps.y, 0.0)) - sampleSdf(pHit - vec3(0.0, eps.y, 0.0)),
    sampleSdf(pHit + vec3(0.0, 0.0, eps.z)) - sampleSdf(pHit - vec3(0.0, 0.0, eps.z))
  );
  vec3 gradPerM = gradRaw / (2.0 * eps);
  float gradMag = length(gradPerM);
  vec3 N = (gradMag > 1e-4) ? (gradPerM / gradMag) : -rd;

  if (!hit) {
    // Stage 6 Eikonal-Normalized Analytical Cone-Traced Sub-Pixel Silhouette AA:
    // First-order Taubin Euclidean distance d = s / |grad(s)| is exact even
    // across steep lateral TSDF/visual-hull walls where |grad(s)| is 5-8x
    // steeper than 1/uTruncM, delivering true ~1.4-px perceptual cone coverage
    // (squared into linear light for HDR FBOs so post-tonemap sRGB ramps evenly).
    float safeGrad = max(gradMag, 1.0 / max(uTruncM, 0.02));
    grazeDistM = max(sBest, 0.0) / safeGrad;
    float pixBest = max(tHit * coneTan, 0.00035);
    float gBest = grazeDistM / pixBest;
    if (gBest >= 1.45) discard;
    float cov = smoothstep(1.45, 0.0, gBest);
    aaAlpha = (uDirectOutput > 0.5 ? cov : (cov * cov)) * 0.96;
    if (aaAlpha < 0.006) discard;
  }
  vec3 V = safeNormalize(uCamPos - pHit, -rd);

  // Stage 4A: Sub-millimeter multi-view live depth snap on head-on continuous
  // patches (recovers crisp glasses bridge, eyelids, cloth folds beyond the
  // 5.3 mm TSDF voxel grid while fading cleanly to zero on silhouettes/motion).
  float rdDotN = dot(rd, N);
  float snapGate = hit ? (smoothstep(0.28, 0.58, -rdDotN) * (1.0 - smoothstep(0.18, 0.55, uMotionFactor))) : 0.0;
  if (snapGate > 0.01) {
    float snapNum = 0.0;
    float snapDen = 0.0;
    for (int i = 0; i < ${VOL_MAX_CAMS}; i++) {
      if (i >= uCamCount) break;
      vec3 toCamS = safeNormalize(uSensorPos[i] - pHit, V);
      float ndcS = dot(N, toCamS);
      if (ndcS <= 0.50) continue;
      vec3 pOptS = uR_w2g[i] * pHit + uT_w2g[i];
      if (pOptS.z <= 0.25) continue;
      vec4 dmS = uDepthMeta[i];
      vec3 uvzS = projectToDepthGrid(pOptS, uDepthIntr[i], uDepthDist0[i], uDepthDist1[i], dmS.zw);
      if (uvzS.x < 2.0 || uvzS.x > dmS.x - 3.0 || uvzS.y < 2.0 || uvzS.y > dmS.y - 3.0) continue;
      ivec2 maxIjS = ivec2(int(dmS.x) - 1, int(dmS.y) - 1);
      ivec2 b0 = clamp(ivec2(floor(uvzS.xy)), ivec2(0), maxIjS - ivec2(1));
      vec4 s00 = fetchCamDepth(i, b0);
      vec4 s10 = fetchCamDepth(i, b0 + ivec2(1, 0));
      vec4 s01 = fetchCamDepth(i, b0 + ivec2(0, 1));
      vec4 s11 = fetchCamDepth(i, b0 + ivec2(1, 1));
      if (s00.a < 0.5 || s10.a < 0.5 || s01.a < 0.5 || s11.a < 0.5 ||
          s00.r < 200.0 || s10.r < 200.0 || s01.r < 200.0 || s11.r < 200.0) continue;
      float z00 = s00.r * 0.001;
      float z10 = s10.r * 0.001;
      float z01 = s01.r * 0.001;
      float z11 = s11.r * 0.001;
      if (max(max(z00, z10), max(z01, z11)) - min(min(z00, z10), min(z01, z11)) > 0.022) continue;
      float bW = 1.0;
      if (uHasNormal[i] > 0.5) {
        bW = fetchCamNormal(i, clamp(ivec2(floor(uvzS.xy + 0.5)), ivec2(0), maxIjS)).a;
        if (bW < 0.55) continue;
      }
      vec2 f = clamp(uvzS.xy - vec2(b0), vec2(0.0), vec2(1.0));
      float dBil = mix(mix(z00, z10, f.x), mix(z01, z11, f.x), f.y);
      float sdS = dBil - uvzS.z;
      if (abs(sdS) > 0.016) continue;
      vec3 camRayOpt = safeNormalize(pOptS, vec3(0.0, 0.0, 1.0));
      vec3 camRayW = safeNormalize(pHit - uSensorPos[i], -toCamS);
      vec3 pShift = camRayW * (sdS / max(camRayOpt.z, 0.55));
      float dT = clamp(dot(pShift, N) / min(rdDotN, -0.28), -0.009, 0.009);
      float wS = pow(ndcS, 4.0) * smoothstep(0.50, 0.72, ndcS) * bW * smoothstep(0.016, 0.003, abs(sdS));
      snapNum += dT * wS;
      snapDen += wS;
    }
    if (snapDen > 1e-4) {
      float deltaT = clamp((snapNum / snapDen) * 0.65 * snapGate, -0.0085, 0.0085);
      tHit += deltaT;
      pHit = ro + rd * tHit;
    }
  }

  // Exact hardware gl_FragDepth for occlusion with floor, rig, environment, overlays.
  vec4 clipPos = uViewProj * vec4(pHit, 1.0);
  float ndcZ = clipPos.z / max(abs(clipPos.w), 1e-6);
  gl_FragDepth = clamp(ndcZ * 0.5 + 0.5, 0.0, 1.0);

  // Stage 6 interior color anchor: on sub-pixel grazing AA fringe rays (!hit),
  // pull the color lookup 6 mm strictly inside the foreground surface so
  // anti-aliased edges ALWAYS sample pure hair/skin/cloth (zero dark/wall halo!).
  vec3 pCol = hit ? pHit : (pHit - N * (grazeDistM + 0.006));

  // Stage 7: Deep macro 5-tap 3D SDF volumetric ambient occlusion (later paired
  // with zero-tap screen-space curvature cavity AO for crisp cloth-fold depth).
  float invTrunc = 1.0 / max(uTruncM, 0.02);
  float occ = 0.0;
  occ += max(0.0, clamp(0.024 * invTrunc, 0.0, 1.0) - max(sampleSdf(pHit + N * 0.024), 0.0)) * 0.34;
  occ += max(0.0, clamp(0.052 * invTrunc, 0.0, 1.0) - max(sampleSdf(pHit + N * 0.052), 0.0)) * 0.26;
  occ += max(0.0, clamp(0.092 * invTrunc, 0.0, 1.0) - max(sampleSdf(pHit + N * 0.092), 0.0)) * 0.18;
  occ += max(0.0, clamp(0.140 * invTrunc, 0.0, 1.0) - max(sampleSdf(pHit + N * 0.140), 0.0)) * 0.13;
  occ += max(0.0, clamp(0.205 * invTrunc, 0.0, 1.0) - max(sampleSdf(pHit + N * 0.205), 0.0)) * 0.09;
  float macroAo = clamp(1.0 - occ * 0.62, 0.46, 1.0);

  // Stage 7: Real-time 7-tap soft-cone 3D SDF directional self-shadowing along
  // the unified 48-deg studio key softbox (matches VOL_SHADOW_FS exactly!).
  // Casts realistic penumbra shadows under chin, brow, raised arms, and folds.
  vec3 Lkey = normalize(vec3(0.32, 0.74, 0.59));
  float selfShadow = 1.0;
  if (dot(N, Lkey) > -0.18) {
    float minVis = 1.0;
    float shDs[7] = float[7](0.045, 0.095, 0.165, 0.260, 0.385, 0.540, 0.720);
    for (int sk = 0; sk < 7; sk++) {
      float dS = shDs[sk];
      vec3 sp = pHit + N * 0.020 + Lkey * dS;
      vec3 sFrac = (sp - uBoxMin) / max(uBoxMax - uBoxMin, vec3(1e-4));
      if (sFrac.x <= 0.01 || sFrac.x >= 0.99 ||
          sFrac.y <= 0.01 || sFrac.y >= 0.99 ||
          sFrac.z <= 0.01 || sFrac.z >= 0.99) {
        break;
      }
      vec3 sUvw = sFrac * (1.0 - uVolInvDim) + 0.5 * uVolInvDim;
      float ss = texture(uSdfVol, sUvw).r;
      // Truncated-SDF-safe widening penumbra (open air ss=1.0 always yields 1.0).
      float penHi = min(0.32 + dS * 0.65, 0.85);
      float vis = smoothstep(-0.35, penHi, ss);
      float atten = 1.0 - 0.32 * (dS / 0.720);
      minVis = min(minVis, mix(1.0, vis, atten));
    }
    selfShadow = clamp(mix(0.36, 1.0, minVis), 0.36, 1.0);
  }

  // Stage 5A Zero-Seam Color Pipeline: 4-ring silhouette-border feathering +
  // 24-px frustum-edge feathering + continuous soft depth-error ramp +
  // edge-preserving 2-Band Laplacian multi-frequency seam blending (wide
  // invisible low-frequency tone blend + razor-sharp single-winner detail) +
  // overlap 3x3 color matrix + hybrid 640x576 live ToF normal injection.
  vec3 dirRgb = vec3(0.0);
  float dirW = 0.0;
  float dirWLow = 0.0;
  float maxWHigh = 0.0;
  int dirHits = 0;
  int bestCam = -1;
  vec2 bestUv = vec2(0.0);
  vec2 bestTexStep = vec2(0.001);
  vec2 bestUvMax = vec2(1.0);
  vec3 bestSrgb = vec3(0.0);
  float bestWHigh = 0.0;
  float bestHasCtex = 0.0;
  vec3 camLin[${VOL_MAX_CAMS}];
  vec2 camUv[${VOL_MAX_CAMS}];
  vec2 camBlurStep[${VOL_MAX_CAMS}];
  float camWLow[${VOL_MAX_CAMS}];
  float camWHigh[${VOL_MAX_CAMS}];
  for (int ci = 0; ci < ${VOL_MAX_CAMS}; ci++) {
    camLin[ci] = vec3(0.0);
    camUv[ci] = vec2(0.0);
    camBlurStep[ci] = vec2(0.008);
    camWLow[ci] = 0.0;
    camWHigh[ci] = 0.0;
  }

  float maxLiveNdc = 0.0;
  vec3 fbRgb = vec3(0.0);
  float fbW = 0.0;
  vec3 detailN = vec3(0.0);
  float detailNW = 0.0;
  vec3 sensorAcc = vec3(0.0);
  float sensorW = 0.0;
  float minCamDist = 10.0;

  for (int i = 0; i < ${VOL_MAX_CAMS}; i++) {
    if (i >= uCamCount) break;
    vec3 pOpt = uR_w2g[i] * pCol + uT_w2g[i];
    if (pOpt.z <= 0.20) continue;

    vec4 dm = uDepthMeta[i];
    vec3 uvz = projectToDepthGrid(pOpt, uDepthIntr[i], uDepthDist0[i], uDepthDist1[i], dm.zw);
    if (uvz.x < 1.0 || uvz.x > dm.x - 2.0 || uvz.y < 1.0 || uvz.y > dm.y - 2.0) {
      continue;
    }

    ivec2 maxIj = ivec2(int(dm.x) - 1, int(dm.y) - 1);
    ivec2 cIj = clamp(ivec2(floor(uvz.xy + 0.5)), ivec2(0), maxIj);
    vec4 dC = fetchCamDepth(i, cIj);
    bool hasD = (dC.a >= 0.5 && dC.r >= 200.0);
    float dObs = hasD ? (dC.r * 0.001) : 0.0;
    float sd = hasD ? (dObs - uvz.z) : 0.0;

    // Occlusion guard: reject distant foreground occluders (> 26 cm in front of pHit),
    // while allowing 6..22 cm blind-spot tangent fallback along curved profiles.
    if (hasD && sd < -0.26) continue;

    // Fetch optical normal + 4-ring silhouette distance ONCE per camera.
    vec4 nC = (uHasNormal[i] > 0.5 && hasD) ? fetchCamNormal(i, cIj) : vec4(0.0, 0.0, -1.0, 1.0);
    float borderRaw = (uHasNormal[i] > 0.5 && hasD) ? clamp(nC.a, 0.0, 1.0) : (hasD ? 1.0 : 0.0);
    float validFrac = hasD ? 1.0 : 0.0;

    // Stage 5A.2 Sub-Pixel Bilinear Border & Depth Smoothing (ONLY near edges/seams!):
    // Eliminates square depth-pixel staircase blocks where a camera silhouette
    // crosses the torso/chest/waist at oblique angles, with 0 extra taps on interior!
    if (borderRaw < 0.99 || !hasD || abs(sd) > 0.015) {
      ivec2 b0 = clamp(ivec2(floor(uvz.xy)), ivec2(0), maxIj - ivec2(1));
      vec2 bf = clamp(uvz.xy - vec2(b0), vec2(0.0), vec2(1.0));
      vec4 d00 = fetchCamDepth(i, b0);
      vec4 d10 = fetchCamDepth(i, b0 + ivec2(1, 0));
      vec4 d01 = fetchCamDepth(i, b0 + ivec2(0, 1));
      vec4 d11 = fetchCamDepth(i, b0 + ivec2(1, 1));
      float v00 = (d00.a >= 0.5 && d00.r >= 200.0) ? 1.0 : 0.0;
      float v10 = (d10.a >= 0.5 && d10.r >= 200.0) ? 1.0 : 0.0;
      float v01 = (d01.a >= 0.5 && d01.r >= 200.0) ? 1.0 : 0.0;
      float v11 = (d11.a >= 0.5 && d11.r >= 200.0) ? 1.0 : 0.0;
      float w00 = (1.0 - bf.x) * (1.0 - bf.y);
      float w10 = bf.x * (1.0 - bf.y);
      float w01 = (1.0 - bf.x) * bf.y;
      float w11 = bf.x * bf.y;
      validFrac = v00 * w00 + v10 * w10 + v01 * w01 + v11 * w11;
      if (v00 + v10 + v01 + v11 > 3.5) {
        float z00 = d00.r * 0.001, z10 = d10.r * 0.001, z01 = d01.r * 0.001, z11 = d11.r * 0.001;
        if (max(max(z00, z10), max(z01, z11)) - min(min(z00, z10), min(z01, z11)) <= 0.035) {
          dObs = z00 * w00 + z10 * w10 + z01 * w01 + z11 * w11;
          sd = dObs - uvz.z;
          hasD = true;
        }
      } else if (validFrac > 0.35) {
        // Stage 7 smooth partial-border interpolation: prevents jagged integer
        // depth-pixel staircase cliffs along oblique camera mask edges.
        float zSum = 0.0, zMinV = 1e6, zMaxV = 0.0;
        if (v00 > 0.5) { float z = d00.r * 0.001; zSum += z * w00; zMinV = min(zMinV, z); zMaxV = max(zMaxV, z); }
        if (v10 > 0.5) { float z = d10.r * 0.001; zSum += z * w10; zMinV = min(zMinV, z); zMaxV = max(zMaxV, z); }
        if (v01 > 0.5) { float z = d01.r * 0.001; zSum += z * w01; zMinV = min(zMinV, z); zMaxV = max(zMaxV, z); }
        if (v11 > 0.5) { float z = d11.r * 0.001; zSum += z * w11; zMinV = min(zMinV, z); zMaxV = max(zMaxV, z); }
        if (zMaxV - zMinV <= 0.045) {
          dObs = zSum / validFrac;
          sd = dObs - uvz.z;
          hasD = true;
        }
      }
      if (uHasNormal[i] > 0.5) {
        float b00 = v00 * clamp(fetchCamNormal(i, b0).a, 0.0, 1.0);
        float b10 = v10 * clamp(fetchCamNormal(i, b0 + ivec2(1, 0)).a, 0.0, 1.0);
        float b01 = v01 * clamp(fetchCamNormal(i, b0 + ivec2(0, 1)).a, 0.0, 1.0);
        float b11 = v11 * clamp(fetchCamNormal(i, b0 + ivec2(1, 1)).a, 0.0, 1.0);
        borderRaw = b00 * w00 + b10 * w10 + b01 * w01 + b11 * w11;
      } else {
        borderRaw = validFrac;
      }
    }

    float borderFade = smoothstep(0.05, 0.95, borderRaw) * smoothstep(0.15, 0.95, validFrac);
    float edgePx = min(min(uvz.x - 1.0, dm.x - 2.0 - uvz.x), min(uvz.y - 1.0, dm.y - 2.0 - uvz.y));
    float fovFade = smoothstep(0.0, 24.0, edgePx);
    float silSoft = mix(0.002, 1.0, borderFade * borderFade) * mix(0.005, 1.0, fovFade);
    float silSharp = mix(0.001, 1.0, borderFade * borderFade * borderFade) * mix(0.005, 1.0, fovFade);

    vec3 toCam = safeNormalize(uSensorPos[i] - pCol, V);
    float ndc = dot(N, toCam);
    minCamDist = min(minCamDist, length(uSensorPos[i] - pCol));

    bool hasCol = false;
    bool usedInwardFb = false;
    vec2 sampledUv = vec2(0.0);
    vec2 blurStep = vec2(0.010);
    vec3 srgb = sampleCamSrgbWithUv(i, pOpt, uvz.xy, maxIj, hasD, hasCol, sampledUv, blurStep);
    if (!hasCol) {
      vec3 pInOpt = uR_w2g[i] * (pCol - N * 0.04) + uT_w2g[i];
      if (pInOpt.z > 0.20) {
        vec3 uvzIn = projectToDepthGrid(pInOpt, uDepthIntr[i], uDepthDist0[i], uDepthDist1[i], dm.zw);
        if (uvzIn.x >= 1.0 && uvzIn.x <= dm.x - 2.0 && uvzIn.y >= 1.0 && uvzIn.y <= dm.y - 2.0) {
          ivec2 cIjIn = clamp(ivec2(floor(uvzIn.xy + 0.5)), ivec2(0), maxIj);
          vec4 dIn = fetchCamDepth(i, cIjIn);
          bool hasDIn = (dIn.a >= 0.5 && dIn.r >= 200.0);
          srgb = sampleCamSrgbWithUv(i, pInOpt, uvzIn.xy, maxIj, hasDIn, hasCol, sampledUv, blurStep);
          usedInwardFb = hasCol;
        }
      }
    }
    if (!hasCol) continue;
    vec3 rawLin = srgbToLinear(clamp(srgb, vec3(0.0), vec3(1.0)));
    vec3 lin = max(uColorMat[i] * rawLin, vec3(0.0));

    // Stage 4D: Localized magenta/chroma-spill seam guard. Weight-only damping
    // leaves genuinely purple clothing untouched (cancels across cameras) while
    // suppressing single-camera WB/chromatic-aberration magenta fringes on seams.
    float magExcess = max(0.0, min(lin.r, lin.b) - lin.g * 1.10) / (max(lin.g, 0.02) + 0.05);
    float chromaGuard = 1.0 / (1.0 + magExcess * magExcess * 8.0);
    float seamChromaW = mix(1.0, chromaGuard, 0.90);

    float derr = hasD ? abs(sd) : 0.18;
    float derrThresh = mix(0.052, 0.072, uMotionFactor);
    float derrDecay = mix(24.0, 16.0, uMotionFactor);
    float depthFade = hasD ? smoothstep(derrThresh, derrThresh * 0.24, derr) : 0.0;
    float grazeFade = smoothstep(0.02, 0.36, ndc);

    if (hasD && !usedInwardFb && ndc > 0.01 && depthFade > 0.002) {
      float ndcSafe = max(ndc, 0.04);
      float freshW = clamp(uCamFresh[i], 0.10, 1.0);
      // Wide smooth low-frequency weight: dissolves exposure/lighting seams invisibly.
      float wLow = pow(ndcSafe, 1.35) * exp(-derr * derrDecay * 0.65) * depthFade * (0.20 + 0.80 * grazeFade) * silSoft * seamChromaW * freshW;
      // Razor-sharp high-frequency weight: single sharpest view owns beard/pores/folds (zero ghosting).
      float highExp = mix(7.2, 4.0, uMotionFactor);
      float wHigh = pow(ndcSafe, highExp) * exp(-derr * derrDecay) * depthFade * (0.12 + 0.88 * grazeFade) * silSharp * seamChromaW * freshW * freshW;

      camLin[i] = lin;
      camUv[i] = sampledUv;
      camBlurStep[i] = blurStep;
      camWLow[i] = wLow;
      camWHigh[i] = wHigh;

      dirRgb += lin * wHigh;
      dirW += wHigh;
      dirWLow += wLow;
      maxWHigh = max(maxWHigh, wHigh);
      dirHits++;
      if (wHigh > bestWHigh) {
        bestWHigh = wHigh;
        bestCam = i;
        bestUv = sampledUv;
        bestUvMax = uColorUvMax[i];
        bestSrgb = clamp(srgb, vec3(0.0), vec3(1.0));
        bestHasCtex = (uHasCtex[i] > 0.5) ? 1.0 : 0.0;
        vec4 cCr = uColorCrop[i];
        if (uHasCtex[i] > 0.5) {
          vec2 cSpan = max(cCr.zw - cCr.xy, vec2(1e-5));
          bestTexStep = clamp((vec2(1.0) / max(uColorSize[i] * cSpan, vec2(32.0))) * uColorUvScale[i], vec2(0.00025), vec2(0.008));
        } else {
          bestTexStep = clamp(vec2(cCr.z, cCr.w) * uColorUvScale[i], vec2(0.0005), vec2(0.008));
        }
      }
      maxLiveNdc = max(maxLiveNdc, ndc * exp(-derr * 16.0) * mix(0.25, 1.0, borderFade));

      // Inject sub-millimeter 640x576 edge-aware live ToF normal detail on head-on
      // directly-observed patches (knuckles, cloth folds, ear/nose contour).
      if (uHasNormal[i] > 0.5 && ndc > 0.16 && derr < 0.048 && borderRaw > 0.25) {
        vec3 nWorldCam = safeNormalize(uR_g2w[i] * nC.xyz, N);
        if (dot(nWorldCam, N) > 0.35) {
          float wn = wHigh * borderRaw;
          detailN += nWorldCam * wn;
          detailNW += wn;
        }
      }
      // Feed smoothly into fbRgb for seamless blind-spot handoffs.
      float wFb = (pow(max(ndc + 0.65, 0.05), 2.0) / (derr + 0.045)) * mix(0.02, 1.0, borderFade) * mix(0.05, 1.0, fovFade) * seamChromaW;
      fbRgb += lin * wFb;
      fbW += wFb;
      sensorAcc += uSensorCol[i] * wLow;
      sensorW += wLow;
    } else {
      float fbPenalty = usedInwardFb ? 0.30 : 1.0;
      float w = (pow(max(ndc + 0.65, 0.05), 2.0) / (derr + 0.035)) * mix(0.02, 1.0, borderFade) * mix(0.05, 1.0, fovFade) * seamChromaW * fbPenalty;
      fbRgb += lin * w;
      fbW += w;
      sensorAcc += uSensorCol[i] * (w * 0.5);
      sensorW += w * 0.5;
    }
  }

  // Stage 5A 2-Band Laplacian Multi-Frequency Seam Reconstruction:
  // Triggered ONLY on true multi-camera overlap seam pixels (dirHits >= 2 and
  // dominant camera < 94% of high-freq weight) -> 0 extra texture taps on ~80%
  // of pixels and zero framerate regression!
  vec3 dirFinalRgb = (dirW > 1e-5) ? (dirRgb / dirW) : vec3(0.0);
  if (uColorMode == 2 && dirHits >= 2 && dirW > 1e-5 && dirWLow > 1e-5 && (maxWHigh / dirW) < 0.94) {
    vec3 lowSum = vec3(0.0);
    vec3 highSum = vec3(0.0);
    for (int i = 0; i < ${VOL_MAX_CAMS}; i++) {
      if (i >= uCamCount) break;
      if (camWLow[i] <= 1e-6 && camWHigh[i] <= 1e-6) continue;
      vec3 cLin = camLin[i];
      vec2 baseUv = camUv[i];
      vec2 st = camBlurStep[i];
      vec2 maxUv = uColorUvMax[i];
      vec2 offs[4] = vec2[4](
        vec2(-st.x, -st.y),
        vec2( st.x, -st.y),
        vec2(-st.x,  st.y),
        vec2( st.x,  st.y)
      );
      vec3 lowAcc = cLin;
      float lowNorm = 1.0;
      for (int t = 0; t < 4; t++) {
        vec2 tUv = clamp(baseUv + offs[t], vec2(0.0), maxUv);
        vec3 tSrgb = sampleColorTex(i, tUv);
        if (uIsIrGray[i] > 0.5) tSrgb = vec3(tSrgb.r);
        if (max(tSrgb.r, max(tSrgb.g, tSrgb.b)) < 0.015) continue;
        vec3 tLin = max(uColorMat[i] * srgbToLinear(clamp(tSrgb, vec3(0.0), vec3(1.0))), vec3(0.0));
        vec3 dCol = tLin - cLin;
        float wT = exp(-dot(dCol, dCol) * 16.0);
        lowAcc += tLin * wT;
        lowNorm += wT;
      }
      vec3 cLow = lowAcc / lowNorm;
      vec3 cHigh = clamp(cLin - cLow, vec3(-0.35), vec3(0.35));
      lowSum += cLow * camWLow[i];
      highSum += cHigh * camWHigh[i];
    }
    dirFinalRgb = max((lowSum / dirWLow) + (highSum / dirW), vec3(0.0));
  }

  // Stage 7 Zero-Pass FidelityFX CAS Micro-Sharpening:
  // 4 L1-cached 1-texel cross taps on the dominant sharpest camera recover
  // fabric weave, eyelashes, beard stubble, and fine facial texture lost to
  // JPEG/trilinear resampling with zero extra FBO pass and zero ringing halos.
  if (hit && uColorMode == 2 && bestCam >= 0 && dirW > 1e-4 && -rdDotN > 0.22) {
    vec3 cB = sampleColorTex(bestCam, clamp(bestUv + vec2(0.0, -bestTexStep.y), vec2(0.0), bestUvMax));
    vec3 cD = sampleColorTex(bestCam, clamp(bestUv + vec2(-bestTexStep.x, 0.0), vec2(0.0), bestUvMax));
    vec3 cF = sampleColorTex(bestCam, clamp(bestUv + vec2( bestTexStep.x, 0.0), vec2(0.0), bestUvMax));
    vec3 cH = sampleColorTex(bestCam, clamp(bestUv + vec2(0.0,  bestTexStep.y), vec2(0.0), bestUvMax));
    if (max(cB.r, max(cB.g, cB.b)) < 0.02) cB = bestSrgb;
    if (max(cD.r, max(cD.g, cD.b)) < 0.02) cD = bestSrgb;
    if (max(cF.r, max(cF.g, cF.b)) < 0.02) cF = bestSrgb;
    if (max(cH.r, max(cH.g, cH.b)) < 0.02) cH = bestSrgb;
    float lE = dot(bestSrgb, vec3(0.299, 0.587, 0.114));
    float lB = dot(cB, vec3(0.299, 0.587, 0.114));
    float lD = dot(cD, vec3(0.299, 0.587, 0.114));
    float lF = dot(cF, vec3(0.299, 0.587, 0.114));
    float lH = dot(cH, vec3(0.299, 0.587, 0.114));
    float mnL = min(lE, min(min(lB, lD), min(lF, lH)));
    float mxL = max(lE, max(max(lB, lD), max(lF, lH)));
    float amp = sqrt(clamp(min(mnL, 1.0 - mxL) / max(mxL, 1e-4), 0.0, 1.0));
    float domFrac = maxWHigh / max(dirW, 1e-5);
    float casBase = mix(mix(-0.085, -0.055, uMotionFactor), mix(-0.155, -0.105, uMotionFactor), bestHasCtex);
    float casPeak = casBase * smoothstep(0.22, 0.55, -rdDotN) * smoothstep(0.52, 0.90, domFrac);
    float wCas = amp * casPeak;
    float lSharp = clamp((lE + (lB + lD + lF + lH) * wCas) / max(1.0 + 4.0 * wCas, 0.25), 0.0, 1.0);
    float lumaRatio = clamp(pow(max(lSharp, 0.002) / max(lE, 0.002), 2.1), 0.78, 1.32);
    dirFinalRgb *= lumaRatio;
  }

  vec3 rgbLin;
  if (dirW > 1e-5 && fbW > 1e-4) {
    float dirMix = smoothstep(0.0, 0.14, dirWLow);
    rgbLin = mix(fbRgb / fbW, dirFinalRgb, dirMix);
  } else if (dirW > 1e-5) {
    rgbLin = dirFinalRgb;
  } else if (fbW > 1e-4) {
    rgbLin = fbRgb / fbW;
  } else {
    rgbLin = vec3(0.18);
  }

  // Stage 3 Fusion4D Canonical 4D Color Memory:
  // 100% live camera RGB ALWAYS wins wherever any camera sees pHit cleanly
  // (maxLiveNdc >= 0.30: live expressions, blinking, hands stay 100% live!).
  // ONLY inside true blind spots or steep grazing seams do we blend the
  // sharpest previously-captured head-on canonical texture.
  if (uHasCanonCol > 0.5 && uColorMode == 2 && (dirW <= 1e-4 || (maxLiveNdc < 0.30 && uMotionFactor < 0.55))) {
    float cw = 0.0;
    vec3 pCanon = warpByBones(pHit, uLiveBoneA, uLiveBoneB, uInvBoneMats, cw);
    if (cw > 0.08) {
      vec3 cFrac = (pCanon - uCanonBoxMin) / max(uCanonBoxMax - uCanonBoxMin, vec3(1e-4));
      if (cFrac.x > 0.02 && cFrac.x < 0.98 &&
          cFrac.y > 0.02 && cFrac.y < 0.98 &&
          cFrac.z > 0.02 && cFrac.z < 0.98) {
        vec3 cUvw = cFrac * (1.0 - uCanonInvDim) + 0.5 * uCanonInvDim;
        vec4 cMem = texture(uCanonColVol, cUvw);
        if (cMem.a > 0.25) {
          vec3 cMemLin = srgbToLinear(clamp(cMem.rgb, vec3(0.0), vec3(1.0)));
          float blindFactor = (dirW <= 1e-4) ? 1.0 : (1.0 - smoothstep(0.06, 0.34, maxLiveNdc));
          float memCap = (dirW <= 1e-4) ? 0.94 : 0.82;
          float memMix = clamp(blindFactor * smoothstep(0.25, 0.68, cMem.a) * smoothstep(0.08, 0.28, cw), 0.0, memCap);
          rgbLin = mix(rgbLin, cMemLin, memMix);
        }
      }
    }
  }
  vec3 sCol = (sensorW > 1e-4) ? (sensorAcc / sensorW) : vec3(0.35, 0.72, 0.96);

  // Stage 7 Hybrid High-Res Normal + Photometric Micro-Relief + Curvature Cavity AO:
  // Compute curvature cavity AO strictly from the hardware-trilinear 3D SDF
  // normal N (silky smooth, zero nearest-neighbor ToF texel speckle!), then
  // blend 640x576 live ToF normal detail + resolution-adaptive CAS micro-relief.
  vec3 dPdx = dFdx(pHit);
  vec3 dPdy = dFdy(pHit);
  float cavityAo = 1.0;
  if (hit && uColorMode == 2) {
    vec3 dNdx = dFdx(N);
    vec3 dNdy = dFdy(N);
    float cx = dot(dNdx, dPdx) / max(dot(dPdx, dPdx), 1e-5);
    float cy = dot(dNdy, dPdy) / max(dot(dPdy, dPdy), 1e-5);
    float concav = clamp(-(cx + cy) * 0.013, 0.0, 0.30) * smoothstep(0.18, 0.48, -rdDotN);
    cavityAo = 1.0 - concav;
  }
  vec3 Nshade = N;
  if (detailNW > 1e-4) {
    vec3 nLive = safeNormalize(detailN / detailNW, N);
    float liveBlend = 0.52 * smoothstep(0.0, 0.22, detailNW);
    Nshade = safeNormalize(mix(N, nLive, liveBlend), N);
  }
  if (hit && dirW > 1e-4 && uColorMode == 2) {
    float luma = dot(rgbLin, vec3(0.2126, 0.7152, 0.0722));
    vec3 r1 = cross(dPdy, Nshade);
    vec3 r2 = cross(Nshade, dPdx);
    float det = dot(dPdx, r1);
    float bumpFade = smoothstep(0.15, 0.48, -rdDotN);
    if (abs(det) > 1e-8 && bumpFade > 0.01) {
      vec3 surfGrad = (r1 * dFdx(luma) + r2 * dFdy(luma)) / det;
      float gLen = length(surfGrad);
      if (gLen > 1e-5) {
        surfGrad *= min(gLen, 3.2) / gLen;
        float bumpGain = mix(0.014, 0.026, bestHasCtex);
        Nshade = safeNormalize(Nshade - surfGrad * (bumpGain * bumpFade), Nshade);
      }
    }
  }
  float ao = clamp(macroAo * cavityAo, 0.42, 1.0);

  vec3 baseCol;
  if (uColorMode == 2) {
    baseCol = rgbLin * ao;
  } else if (uColorMode == 1) {
    baseCol = mix(sCol, vec3(0.11, 0.64, 0.98), 0.62) * (1.15 * ao);
  } else if (uColorMode == 3) {
    float span = max(uDepthRangeM.y - uDepthRangeM.x, 0.05);
    baseCol = depthRampLinear((minCamDist - uDepthRangeM.x) / span) * ao;
  } else if (uColorMode == 4) {
    float l = dot(rgbLin, vec3(0.2126, 0.7152, 0.0722));
    baseCol = vec3(l, l * 1.02, min(1.0, l * 1.06)) * ao;
  } else {
    baseCol = sCol * ao;
  }

  // Stage 7 Cinema Photorealism Relighting + Material-Aware BRDF:
  // Energy-conserved 3-point studio lighting (~4:1 key-to-shadow ratio, keeps
  // white cotton safely below bloom knee so clothing never glows like a cutout),
  // dark-shadow violet sensor cleanup, velvety Charlie-sheen cloth vs. dual-lobe
  // subsurface skin vs. overhead hair sheen.
  float ndv = clamp(abs(dot(Nshade, V)), 0.0, 1.0);
  vec3 lit;
  if (uColorMode == 2) {
    // 1. Gentle vertical macro-irradiance delighting + dark low-green violet
    // sensor noise neutralization (strictly dark-gated, preserves saturated reds).
    float macroIrr = mix(0.90, 1.10, clamp(N.y * 0.5 + 0.5, 0.0, 1.0));
    vec3 albedo = rgbLin / mix(1.0, macroIrr, 0.60);
    float lumaRaw = dot(albedo, vec3(0.2126, 0.7152, 0.0722));
    float darkGate = 1.0 - smoothstep(0.06, 0.25, lumaRaw);
    float violetExc = max(0.0, min(albedo.r, albedo.b) - albedo.g * 1.03);
    float violetMask = clamp(violetExc / (max(lumaRaw, 0.015) + 0.025), 0.0, 1.0) * darkGate;
    vec3 neutralDark = vec3(lumaRaw * 0.96, lumaRaw * 1.00, lumaRaw * 0.98);
    albedo = mix(albedo, neutralDark, violetMask * 0.78);

    // 2. Smooth continuous material segmentation (skin vs. hair/dark vs. cloth).
    float lumaA = dot(albedo, vec3(0.2126, 0.7152, 0.0722));
    float rgRat = albedo.r / max(albedo.g, 0.015);
    float rbRat = albedo.r / max(albedo.b, 0.015);
    float gbRat = albedo.g / max(albedo.b, 0.015);
    float skinMask = smoothstep(1.22, 1.52, rgRat)
                   * smoothstep(1.38, 1.85, rbRat)
                   * smoothstep(0.95, 1.22, gbRat)
                   * smoothstep(0.022, 0.085, lumaA)
                   * (1.0 - smoothstep(0.68, 0.88, lumaA));
    float hairMask = (1.0 - smoothstep(0.035, 0.14, lumaA)) * (1.0 - skinMask);
    float clothMask = clamp(1.0 - skinMask - hairMask * 0.75, 0.0, 1.0);

    // 3. Energy-Conserved 3-Point Cinema Studio Lighting (Key + Cool Fill + Back Kicker):
    // Peak frontal diffuse sits ~0.87 so bright cotton stays crisp below the
    // HDR bloom knee (zero glowing cutout halo!) while dark folds & cast shadows
    // drop naturally to ~0.20 for authentic ~4:1 cinema studio modeling.
    float ndlKey = dot(Nshade, Lkey);
    float wrapCloth = clamp((ndlKey + 0.32) / 1.32, 0.0, 1.0);
    vec3 wrapSkin = vec3(
      clamp((ndlKey + 0.58) / 1.58, 0.0, 1.0),
      clamp((ndlKey + 0.38) / 1.38, 0.0, 1.0),
      clamp((ndlKey + 0.24) / 1.24, 0.0, 1.0)
    );
    vec3 keyDiff = mix(vec3(wrapCloth), wrapSkin, skinMask) * vec3(1.04, 1.00, 0.94) * selfShadow;

    float hemiT = clamp(Nshade.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 hemiFill = mix(vec3(0.30, 0.34, 0.41), vec3(0.56, 0.61, 0.69), hemiT) * ao;

    // Back-top cinema hair & shoulder kicker separates the silhouette cleanly
    // in 360-deg orbits and keeps back views sculpturally lit.
    vec3 Lrim = normalize(vec3(-0.38, 0.60, -0.70));
    float ndlRim = clamp((dot(Nshade, Lrim) + 0.22) / 1.22, 0.0, 1.0);
    vec3 rimDiff = vec3(0.84, 0.91, 1.02) * (ndlRim * 0.34) * ao;

    vec3 rawStudio = 0.64 * keyDiff + 0.48 * hemiFill + rimDiff;
    vec3 studioIrr = mix(vec3(ao * mix(1.0, selfShadow, 0.82)), rawStudio, 0.82);

    // Warm Pre-Integrated Subsurface Skin Scattering along cheek/jaw/hand terminators.
    float termBand = smoothstep(-0.32, 0.16, ndlKey) * (1.0 - smoothstep(0.16, 0.66, ndlKey));
    vec3 sssTint = vec3(0.20, 0.058, 0.018) * (skinMask * termBand * ao * selfShadow);

    vec3 relitAlbedo = albedo * (studioIrr + sssTint);
    lit = applyCaptureLighting(relitAlbedo, pHit, Nshade, ndv);

    // 4. Material-Aware Studio BRDF (0 extra texture taps):
    // - Cloth: matte cotton (rough=0.84, near-zero plastic glare) + soft Charlie velvet grazing lift.
    // - Skin: dual-lobe studio portrait specular (pore glint + dermal sheen).
    // - Hair: soft overhead softbox sheen separating dark hair from cyclorama.
    float roomGain = uRoomBrightness * evalRoomFactor();
    vec3 R = reflect(-V, Nshade);
    float topBox = smoothstep(0.50, 0.92, R.y) * smoothstep(0.75, 0.10, length(R.xz));
    float sideStrips = smoothstep(0.58, 0.94, abs(R.x)) * smoothstep(-0.15, 0.35, R.y) * (1.0 - smoothstep(0.55, 0.92, R.y));
    vec3 envRefl = vec3(1.00, 0.98, 0.95) * topBox * 0.82 + vec3(0.84, 0.91, 1.02) * sideStrips * 0.42;

    float rough = mix(mix(0.84, 0.38, hairMask), 0.30, skinMask);
    float a2 = rough * rough;
    vec3 H = safeNormalize(Lkey + V, Nshade);
    float ndh = clamp(dot(Nshade, H), 0.0, 1.0);
    float ndlPos = clamp(ndlKey, 0.0, 1.0);
    float denom = ndh * ndh * (a2 - 1.0) + 1.0;
    float ggx = a2 / max(3.14159 * denom * denom, 1e-4);
    // Broad secondary dermal lobe for realistic portrait skin glow.
    float a2Broad = 0.58 * 0.58;
    float denomB = ndh * ndh * (a2Broad - 1.0) + 1.0;
    float ggxBroad = a2Broad / max(3.14159 * denomB * denomB, 1e-4);
    float specD = mix(ggx, ggx * 0.65 + ggxBroad * 0.35, skinMask);

    float fres = 0.024 + 0.976 * pow(1.0 - ndv, 4.4);
    float specScale = mix(mix(0.008, 0.044, hairMask), 0.050, skinMask);
    float keySpec = min(specD * fres * ndlPos * ao * selfShadow * specScale, 0.12);
    vec3 iblSpec = envRefl * fres * ao * mix(mix(0.006, 0.062, hairMask), 0.072, skinMask);

    // Tactile Charlie-sheen cotton micro-fiber lift + subtle skin/hair studio rim.
    float clothSheen = pow(1.0 - ndv, 3.2) * (0.30 + 0.70 * wrapCloth) * ao * selfShadow * clothMask;
    vec3 sheenCol = (albedo * 0.55 + vec3(0.06, 0.07, 0.09)) * (clothSheen * 0.052);
    float rimPow = pow(1.0 - ndv, 3.4) * ao * (0.35 + 0.65 * ndlRim);
    vec3 rimCol = mix(
      vec3(0.24, 0.28, 0.36) * (0.045 * hairMask),
      (vec3(0.36, 0.16, 0.07) + albedo * 0.28) * 0.058,
      skinMask
    );
    lit += (keySpec * vec3(1.00, 0.98, 0.95) + iblSpec + sheenCol + rimPow * rimCol) * roomGain;
  } else {
    lit = applyCaptureLighting(baseCol, pHit, Nshade, ndv) * mix(1.0, selfShadow, 0.85);
  }
  fragColor = vec4(encodeSceneColor(lit), aaAlpha);
}
`;

// Pass 5: Real-time 1-draw 3D Volumetric Soft Floor Shadow (cone-traced directly
// through uSdfVol onto y = 0.003 over the honed-basalt studio floor).
export const VOL_SHADOW_VS = `${HEADER}
uniform mat4 uViewProj;
uniform vec4 uShadowRect; // (x0, z0, x1, z1)

out vec2 vWorldXZ;
out vec2 vUv;

void main() {
  vec2 corners[6] = vec2[6](
    vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(1.0, 1.0),
    vec2(0.0, 0.0), vec2(1.0, 1.0), vec2(0.0, 1.0)
  );
  vec2 uv = corners[gl_VertexID];
  vUv = uv;
  vec2 xz = mix(uShadowRect.xy, uShadowRect.zw, uv);
  vWorldXZ = xz;
  gl_Position = uViewProj * vec4(xz.x, 0.003, xz.y, 1.0);
}
`;

export const VOL_SHADOW_FS = `${HEADER}
uniform sampler3D uSdfVol;
uniform vec3 uBoxMin;
uniform vec3 uBoxMax;
uniform vec3 uVolInvDim;

in vec2 vWorldXZ;
in vec2 vUv;

out vec4 fragColor;

float sampleSdfClamped(vec3 p) {
  vec3 span = max(uBoxMax - uBoxMin, vec3(1e-4));
  vec3 frac = (p - uBoxMin) / span;
  if (frac.x <= 0.005 || frac.x >= 0.995 ||
      frac.y <= 0.005 || frac.y >= 0.995 ||
      frac.z <= 0.005 || frac.z >= 0.995) {
    return 1.0;
  }
  vec3 uvw = frac * (1.0 - uVolInvDim) + 0.5 * uVolInvDim;
  return texture(uSdfVol, uvw).r;
}

void main() {
  vec3 p0 = vec3(vWorldXZ.x, 0.003, vWorldXZ.y);
  // Stage 7: Unified 48-deg studio key softbox direction matching VOL_RAYMARCH_FS.
  vec3 L = normalize(vec3(0.32, 0.74, 0.59));

  // Tight grounded foot-contact occlusion (0.025..0.15 m) + soft directional
  // body drop shadow (0.28..1.38 m) with realistic area-light penumbra.
  float occ = 0.0;
  float hs[8] = float[8](0.025, 0.075, 0.15, 0.28, 0.46, 0.70, 1.00, 1.38);
  float ws[8] = float[8](0.42, 0.30, 0.20, 0.14, 0.11, 0.09, 0.07, 0.05);
  for (int k = 0; k < 8; k++) {
    float h = hs[k];
    vec3 p = p0 + L * h;
    float s = sampleSdfClamped(p);
    // Wider cone softness higher above the floor (realistic area-light penumbra).
    float r = h * 0.18;
    if (k >= 2) {
      float s1 = sampleSdfClamped(p + vec3( r, 0.0, 0.0));
      float s2 = sampleSdfClamped(p + vec3(-r, 0.0, 0.0));
      float s3 = sampleSdfClamped(p + vec3(0.0, 0.0,  r));
      float s4 = sampleSdfClamped(p + vec3(0.0, 0.0, -r));
      s = min(s, 0.25 * (s1 + s2 + s3 + s4));
    }
    float hitW = smoothstep(0.58 + h * 0.16, -0.35, s);
    occ += hitW * ws[k];
  }

  float edge = smoothstep(0.0, 0.18, min(min(vUv.x, 1.0 - vUv.x), min(vUv.y, 1.0 - vUv.y)));
  float shadow = mix(1.0, clamp(1.0 - occ * 0.86, 0.16, 1.0), edge);
  fragColor = vec4(vec3(shadow), 1.0);
}
`;

// Pass 6 (Stage 4C): Real-time 1-draw subtle honed-basalt floor reflection.
// Reuses VOL_SHADOW_VS over a ground quad at y = 0.003, marching reflected rays
// through uCoarseVol + uSdfVol up to ~1.1 m above the floor with realistic
// Fresnel + roughness height decay (grounded gallery sheen, never a mirror).
export const VOL_REFLECT_FS = `${HEADER}
${COMMON_MATH}
${DIRECT_OUT_GLSL}
${PROJ_DEPTH_GLSL}
${DEPTH_SAMPLER_SWITCH_GLSL}
${COLOR_SAMPLER_SWITCH_GLSL}
${SAMPLE_CAM_SRGB_GLSL}

uniform sampler3D uSdfVol;
uniform sampler3D uCoarseVol;
uniform int uCamCount;
uniform vec3 uCamPos;
uniform vec3 uBoxMin;
uniform vec3 uBoxMax;
uniform vec3 uVolInvDim;
uniform ivec3 uCoarseDim;
uniform float uFineStepM;
uniform float uCoarseStepM;
uniform int uColorMode;

uniform mat3 uR_w2g[${VOL_MAX_CAMS}];
uniform vec3 uT_w2g[${VOL_MAX_CAMS}];
uniform vec3 uSensorPos[${VOL_MAX_CAMS}];
uniform vec3 uSensorCol[${VOL_MAX_CAMS}];
uniform mat3 uColorMat[${VOL_MAX_CAMS}];
uniform vec4 uDepthIntr[${VOL_MAX_CAMS}];
uniform vec4 uDepthDist0[${VOL_MAX_CAMS}];
uniform vec4 uDepthDist1[${VOL_MAX_CAMS}];
uniform vec4 uDepthMeta[${VOL_MAX_CAMS}];

in vec2 vWorldXZ;
in vec2 vUv;

out vec4 fragColor;

float sampleSdfRefl(vec3 pWorld) {
  vec3 frac = (pWorld - uBoxMin) / max(uBoxMax - uBoxMin, vec3(1e-4));
  vec3 uvw = frac * (1.0 - uVolInvDim) + 0.5 * uVolInvDim;
  return texture(uSdfVol, uvw).r;
}

float sampleCoarseRefl(vec3 pWorld) {
  vec3 frac = clamp((pWorld - uBoxMin) / max(uBoxMax - uBoxMin, vec3(1e-4)), vec3(0.0), vec3(0.9999));
  ivec3 cij = clamp(ivec3(frac * vec3(uCoarseDim)), ivec3(0), uCoarseDim - ivec3(1));
  return texelFetch(uCoarseVol, cij, 0).r;
}

void main() {
  if (uCamPos.y <= 0.04) discard;
  vec3 pFloor = vec3(vWorldXZ.x, 0.003, vWorldXZ.y);
  vec3 viewDir = safeNormalize(pFloor - uCamPos, vec3(0.0, -1.0, 0.0));
  float ndvFloor = -viewDir.y;
  if (ndvFloor <= 0.01) discard;

  vec3 rd = safeNormalize(vec3(viewDir.x, -viewDir.y, viewDir.z), vec3(0.0, 1.0, 0.0));
  vec3 ro = pFloor + rd * 0.015;

  vec3 safeRd = vec3(
    abs(rd.x) < 1e-6 ? 1e-6 : rd.x,
    abs(rd.y) < 1e-6 ? 1e-6 : rd.y,
    abs(rd.z) < 1e-6 ? 1e-6 : rd.z
  );
  vec3 invRd = 1.0 / safeRd;
  vec3 t1 = (uBoxMin - ro) * invRd;
  vec3 t2 = (uBoxMax - ro) * invRd;
  vec3 tMinV = min(t1, t2);
  vec3 tMaxV = max(t1, t2);
  float tMin = max(max(tMinV.x, max(tMinV.y, tMinV.z)), 0.01);
  float tMax = min(min(tMaxV.x, min(tMaxV.y, tMaxV.z)), 1.65);
  if (tMax <= tMin) discard;

  float stepFine = max(uFineStepM * 2.4, 0.016);
  float stepCoarse = max(uCoarseStepM * 1.15, 0.032);
  float tCur = tMin;
  float tPrev = tMin;
  bool hasPrev = false;
  bool hit = false;
  float tHit = tMin;

  for (int k = 0; k < 44; k++) {
    if (tCur > tMax) break;
    vec3 pCur = ro + rd * tCur;
    if (pCur.y > 1.15) break;
    if (sampleCoarseRefl(pCur) > 0.20) {
      tPrev = tCur;
      hasPrev = false;
      tCur += stepCoarse;
      continue;
    }
    float sCur = sampleSdfRefl(pCur);
    if (sCur <= 0.0) {
      if (hasPrev) {
        float tLo = tPrev;
        float tHi = tCur;
        for (int bi = 0; bi < 3; bi++) {
          float tm = 0.5 * (tLo + tHi);
          if (sampleSdfRefl(ro + rd * tm) > 0.0) tLo = tm;
          else tHi = tm;
        }
        tHit = 0.5 * (tLo + tHi);
      } else {
        tHit = tCur;
      }
      hit = true;
      break;
    }
    tPrev = tCur;
    hasPrev = true;
    tCur += stepFine;
  }
  if (!hit) discard;

  vec3 pHit = ro + rd * tHit;
  float h = max(pHit.y, 0.0);
  float hFade = exp(-h * 1.65) * smoothstep(1.30, 0.02, h);
  float edge = smoothstep(0.0, 0.20, min(min(vUv.x, 1.0 - vUv.x), min(vUv.y, 1.0 - vUv.y)));
  float fres = 0.14 + 0.30 * pow(1.0 - clamp(ndvFloor, 0.0, 1.0), 2.5);
  float alpha = clamp(fres * hFade * edge, 0.0, 0.38);
  if (alpha < 0.004) discard;

  vec3 rgbLin = vec3(0.14, 0.16, 0.20);
  if (uColorMode == 2 || uColorMode == 4) {
    vec3 acc = vec3(0.0);
    float wAcc = 0.0;
    for (int i = 0; i < ${VOL_MAX_CAMS}; i++) {
      if (i >= uCamCount) break;
      vec3 pOpt = uR_w2g[i] * pHit + uT_w2g[i];
      if (pOpt.z <= 0.20) continue;
      vec4 dm = uDepthMeta[i];
      vec3 uvz = projectToDepthGrid(pOpt, uDepthIntr[i], uDepthDist0[i], uDepthDist1[i], dm.zw);
      if (uvz.x < 1.0 || uvz.x > dm.x - 2.0 || uvz.y < 1.0 || uvz.y > dm.y - 2.0) continue;
      ivec2 maxIj = ivec2(int(dm.x) - 1, int(dm.y) - 1);
      ivec2 cIj = clamp(ivec2(floor(uvz.xy + 0.5)), ivec2(0), maxIj);
      vec4 dC = fetchCamDepth(i, cIj);
      bool hasD = (dC.a >= 0.5 && dC.r >= 200.0);
      float sd = hasD ? (dC.r * 0.001 - uvz.z) : 0.0;
      if (hasD && sd < -0.26) continue;
      bool hasCol = false;
      vec3 srgb = sampleCamSrgb(i, pOpt, uvz.xy, maxIj, hasD, hasCol);
      if (!hasCol) continue;
      vec3 lin = max(uColorMat[i] * srgbToLinear(clamp(srgb, vec3(0.0), vec3(1.0))), vec3(0.0));
      float derr = hasD ? abs(sd) : 0.14;
      float w = exp(-derr * 16.0);
      acc += lin * w;
      wAcc += w;
    }
    if (wAcc > 1e-4) {
      rgbLin = acc / wAcc;
      if (uColorMode == 4) {
        float l = dot(rgbLin, vec3(0.2126, 0.7152, 0.0722));
        rgbLin = vec3(l, l * 1.02, min(1.0, l * 1.06));
      }
    }
  } else if (uColorMode == 1) {
    rgbLin = vec3(0.11, 0.64, 0.98);
  } else {
    rgbLin = uSensorCol[0];
  }

  // Additive dielectric Fresnel specular reflection on dark honed basalt floor.
  vec3 reflLin = rgbLin * vec3(0.95, 0.98, 1.05);
  fragColor = vec4(encodeAdditiveColor(reflLin), alpha);
}
`;

// Reusable scratch arrays for zero-allocation tight connected-cluster bounding box.
const BBOX_CAP = 1024;
const BBOX_GX = 13;
const BBOX_GY = 15;
const BBOX_GZ = 13;
const BBOX_CELLS = BBOX_GX * BBOX_GY * BBOX_GZ;
const BBOX_CELL_M = 0.24;
const _bx = new Float32Array(BBOX_CAP);
const _by = new Float32Array(BBOX_CAP);
const _bz = new Float32Array(BBOX_CAP);
const _bSort = new Float32Array(BBOX_CAP);
const _bGridHead = new Int32Array(BBOX_CELLS).fill(-1);
const _bGridNext = new Int32Array(BBOX_CAP);
const _bCellState = new Uint8Array(BBOX_CELLS); // 0=unvisited, 1=kept, 2=visited-other
const _bTouched = new Int32Array(BBOX_CAP);
const _bBfsQ = new Int32Array(BBOX_CELLS);
const _bCompCells = new Int32Array(BBOX_CELLS);
const MOT_GRID_N = 12;
const MOT_GRID_LEN = MOT_GRID_N * MOT_GRID_N;
const _mDeltaScratch = new Float32Array(MOT_GRID_LEN * VOL_MAX_CAMS);

function medianOf(src, n) {
  const s = _bSort.subarray(0, n);
  s.set(src.subarray(0, n));
  s.sort();
  return s[n >> 1];
}

export class LiveVolumeRenderer {
  constructor(gl, { mobile = false } = {}) {
    this.gl = gl;
    this._supported = null;
    this._disposed = false;
    this._volNx = mobile ? VOL_MOBILE_NX : VOL_NX;
    this._volNy = mobile ? VOL_MOBILE_NY : VOL_NY;
    this._volNz = mobile ? VOL_MOBILE_NZ : VOL_NZ;
    this._canonNx = mobile ? CANON_MOBILE_NX : CANON_NX;
    this._canonNy = mobile ? CANON_MOBILE_NY : CANON_NY;
    this._canonNz = mobile ? CANON_MOBILE_NZ : CANON_NZ;
    this._coarseNx = Math.floor(this._volNx / COARSE_DIV);
    this._coarseNy = Math.floor(this._volNy / COARSE_DIV);
    this._coarseNz = Math.floor(this._volNz / COARSE_DIV);

    this._fsVao = null;
    this._whiteTex = null;
    this._progCanon = null;
    this._progBuild = null;
    this._progSmooth = null;
    this._progCoarse = null;
    this._progRaymarch = null;
    this._progShadow = null;
    this._progReflect = null;

    this._volFbo = null;
    this._canonFbo = null;
    this._canonSupported = null;
    this._canonSdfVols = [null, null];
    this._canonColVols = [null, null];
    this._canonIdx = 0;
    this._hasCanonData = false;
    this._canonUpdateCount = 0;
    this._rebuildCount = 0;
    this._warp = new SkeletonWarpTracker();

    this._rawVols = [null, null];
    this._rawIdx = 0;
    this._hasPrevRaw = false;
    this._workVolA = null;
    this._workVolB = null;
    this._coarseVol = null;
    this._activeVolTex = null;
    this._hasVolume = false;
    this._lastBuildSig = '';
    this._lastTruncM = 0.040;

    this._boxMin = new Float32Array([-0.6, 0.0, -0.6]);
    this._boxMax = new Float32Array([0.6, 1.85, 0.6]);
    this._prevBoxMin = new Float32Array([-0.6, 0.0, -0.6]);
    this._prevBoxMax = new Float32Array([0.6, 1.85, 0.6]);
    this._hasBox = false;
    this._motionFactor = 0.0;
    this._lastMotionMs = 0;
    this._lastCentroid = new Float32Array(3);
    this._lastSpan = new Float32Array(3);
    this._hasCentroid = false;
    this._boundsSpeedMps = 0.0;
    this._depthSpeedMps = 0.0;
    this._prevDepthSamples = new Map();
    this._stillFrames = 0;
    this._ctexLatched = false;

    // Preallocated uniform staging arrays (zero per-frame GC).
    this._uR_w2g = new Float32Array(VOL_MAX_CAMS * 9);
    this._uT_w2g = new Float32Array(VOL_MAX_CAMS * 3);
    this._uR_g2w = new Float32Array(VOL_MAX_CAMS * 9);
    this._uSensorPos = new Float32Array(VOL_MAX_CAMS * 3);
    this._uSensorCol = new Float32Array(VOL_MAX_CAMS * 3);
    this._uColorMat = new Float32Array(VOL_MAX_CAMS * 9);
    this._uIsIrGray = new Float32Array(VOL_MAX_CAMS);
    this._uHasNormal = new Float32Array(VOL_MAX_CAMS);
    this._uCamFresh = new Float32Array(VOL_MAX_CAMS).fill(1.0);
    this._uDepthIntr = new Float32Array(VOL_MAX_CAMS * 4);
    this._uDepthDist0 = new Float32Array(VOL_MAX_CAMS * 4);
    this._uDepthDist1 = new Float32Array(VOL_MAX_CAMS * 4);
    this._uDepthMeta = new Float32Array(VOL_MAX_CAMS * 4);
    this._uHasCtex = new Float32Array(VOL_MAX_CAMS);
    this._uR_g2c = new Float32Array(VOL_MAX_CAMS * 9);
    this._uT_g2c = new Float32Array(VOL_MAX_CAMS * 3);
    this._uColorIntr = new Float32Array(VOL_MAX_CAMS * 4);
    this._uColorDist0 = new Float32Array(VOL_MAX_CAMS * 4);
    this._uColorDist1 = new Float32Array(VOL_MAX_CAMS * 4);
    this._uColorSize = new Float32Array(VOL_MAX_CAMS * 2);
    this._uColorCrop = new Float32Array(VOL_MAX_CAMS * 4);
    this._uColorUvScale = new Float32Array(VOL_MAX_CAMS * 2);
    this._uColorUvMax = new Float32Array(VOL_MAX_CAMS * 2);
  }

  isSupported() {
    if (this._disposed || !this.gl) return false;
    if (this._supported !== null) return this._supported;
    const gl = this.gl;
    if (
      gl.TEXTURE_3D === undefined ||
      gl.RG16F === undefined ||
      gl.HALF_FLOAT === undefined ||
      typeof gl.texImage3D !== 'function' ||
      typeof gl.framebufferTextureLayer !== 'function'
    ) {
      this._supported = false;
      return false;
    }
    if (typeof gl.getExtension === 'function') {
      gl.getExtension('EXT_color_buffer_float');
      gl.getExtension('EXT_color_buffer_half_float');
    }
    this._supported = true;
    return true;
  }

  _makeVol3dTex(nx, ny, nz, internalFmt, fmt, filter, type = null) {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_3D, tex);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);
    gl.texImage3D(gl.TEXTURE_3D, 0, internalFmt, nx, ny, nz, 0, fmt, type || gl.HALF_FLOAT, null);
    gl.bindTexture(gl.TEXTURE_3D, null);
    return tex;
  }

  _ensureCanonResources(restoreFbo = null) {
    if (this._canonSupported === false) return false;
    if (
      this._progCanon && this._canonFbo &&
      this._canonSdfVols[0] && this._canonSdfVols[1] &&
      this._canonColVols[0] && this._canonColVols[1]
    ) {
      return true;
    }
    const gl = this.gl;
    if (typeof gl.drawBuffers !== 'function' || gl.COLOR_ATTACHMENT1 === undefined || gl.RGBA8 === undefined) {
      this._canonSupported = false;
      return false;
    }
    try {
      this._progCanon = createProgram(gl, 'vol_canon_update', VOL_FULLSCREEN_VS, VOL_CANON_UPDATE_FS);
      this._canonSdfVols[0] = this._makeVol3dTex(this._canonNx, this._canonNy, this._canonNz, gl.RG16F, gl.RG, gl.LINEAR, gl.HALF_FLOAT);
      this._canonSdfVols[1] = this._makeVol3dTex(this._canonNx, this._canonNy, this._canonNz, gl.RG16F, gl.RG, gl.LINEAR, gl.HALF_FLOAT);
      this._canonColVols[0] = this._makeVol3dTex(this._canonNx, this._canonNy, this._canonNz, gl.RGBA8, gl.RGBA, gl.LINEAR, gl.UNSIGNED_BYTE);
      this._canonColVols[1] = this._makeVol3dTex(this._canonNx, this._canonNy, this._canonNz, gl.RGBA8, gl.RGBA, gl.LINEAR, gl.UNSIGNED_BYTE);

      this._canonFbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, this._canonFbo);
      gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, this._canonSdfVols[0], 0, 0);
      gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, this._canonColVols[0], 0, 0);
      gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
      const st = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
      gl.bindFramebuffer(gl.FRAMEBUFFER, restoreFbo);
      if (st !== gl.FRAMEBUFFER_COMPLETE) {
        this._disposeCanonResources();
        this._canonSupported = false;
        return false;
      }
      this._canonSupported = true;
      return true;
    } catch {
      this._disposeCanonResources();
      this._canonSupported = false;
      return false;
    }
  }

  _disposeCanonResources() {
    const gl = this.gl;
    if (gl) {
      if (this._canonFbo) gl.deleteFramebuffer(this._canonFbo);
      if (this._canonSdfVols[0]) gl.deleteTexture(this._canonSdfVols[0]);
      if (this._canonSdfVols[1]) gl.deleteTexture(this._canonSdfVols[1]);
      if (this._canonColVols[0]) gl.deleteTexture(this._canonColVols[0]);
      if (this._canonColVols[1]) gl.deleteTexture(this._canonColVols[1]);
      if (this._progCanon && this._progCanon.prog) gl.deleteProgram(this._progCanon.prog);
    }
    this._canonFbo = null;
    this._canonSdfVols = [null, null];
    this._canonColVols = [null, null];
    this._progCanon = null;
    this._hasCanonData = false;
  }

  resetMemory() {
    this._hasCanonData = false;
    this._canonUpdateCount = 0;
    this._hasPrevRaw = false;
    this._lastBuildSig = '';
    this._motionFactor = 0.0;
    this._boundsSpeedMps = 0.0;
    this._depthSpeedMps = 0.0;
    this._prevDepthSamples.clear();
    this._stillFrames = 0;
    this._ctexLatched = false;
    this._hasCentroid = false;
    this._lastMotionMs = 0;
    if (this._warp) this._warp.clear();
  }

  _ensureResources(restoreFbo = null) {
    if (!this.isSupported()) return false;
    if (
      this._progBuild && this._progSmooth && this._progCoarse &&
      this._progRaymarch && this._progShadow && this._progReflect &&
      this._rawVols[0] && this._rawVols[1] && this._workVolA && this._workVolB && this._coarseVol
    ) {
      return true;
    }
    const gl = this.gl;
    try {
      this._fsVao = createFullscreenVao(gl);
      this._progBuild = createProgram(gl, 'vol_build', VOL_FULLSCREEN_VS, VOL_BUILD_FS);
      this._progSmooth = createProgram(gl, 'vol_smooth', VOL_FULLSCREEN_VS, VOL_SMOOTH_FS);
      this._progCoarse = createProgram(gl, 'vol_coarse', VOL_FULLSCREEN_VS, VOL_COARSE_FS);
      this._progRaymarch = createProgram(gl, 'vol_raymarch', VOL_FULLSCREEN_VS, VOL_RAYMARCH_FS);
      this._progShadow = createProgram(gl, 'vol_shadow', VOL_SHADOW_VS, VOL_SHADOW_FS);
      this._progReflect = createProgram(gl, 'vol_reflect', VOL_SHADOW_VS, VOL_REFLECT_FS);

      const wt = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, wt);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 0]));
      gl.bindTexture(gl.TEXTURE_2D, null);
      this._whiteTex = wt;

      this._rawVols[0] = this._makeVol3dTex(this._volNx, this._volNy, this._volNz, gl.RG16F, gl.RG, gl.LINEAR);
      this._rawVols[1] = this._makeVol3dTex(this._volNx, this._volNy, this._volNz, gl.RG16F, gl.RG, gl.LINEAR);
      this._workVolA = this._makeVol3dTex(this._volNx, this._volNy, this._volNz, gl.RG16F, gl.RG, gl.LINEAR);
      this._workVolB = this._makeVol3dTex(this._volNx, this._volNy, this._volNz, gl.RG16F, gl.RG, gl.LINEAR);
      // Use RG16F for coarse skip grid too so we never rely on R16F FBO quirks.
      this._coarseVol = this._makeVol3dTex(this._coarseNx, this._coarseNy, this._coarseNz, gl.RG16F, gl.RG, gl.NEAREST);

      this._volFbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, this._volFbo);
      gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, this._rawVols[0], 0, 0);
      const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
      gl.bindFramebuffer(gl.FRAMEBUFFER, restoreFbo);
      if (status !== gl.FRAMEBUFFER_COMPLETE) {
        if (typeof console !== 'undefined' && typeof console.warn === 'function') {
          console.warn('[LiveVolumeRenderer] 3D RG16F FBO incomplete:', status);
        }
        this.dispose();
        this._disposed = false;
        this._supported = false;
        return false;
      }
      this._activeVolTex = this._workVolA;
      return true;
    } catch (err) {
      if (typeof console !== 'undefined' && typeof console.error === 'function') {
        console.error('[LiveVolumeRenderer] init failed:', err);
      }
      this._supported = false;
      return false;
    }
  }

  _updateBounds(items, nowMsVal = 0) {
    let n = 0;
    const perCamBudget = Math.max(16, Math.floor(BBOX_CAP / Math.max(items.length, 1)));
    const gridN = Math.max(4, Math.floor(Math.sqrt(perCamBudget)));

    for (let i = 0; i < items.length && n < BBOX_CAP; i++) {
      const it = items[i];
      const f = it.frame;
      const cal = it.calib;
      const tf = it.transforms;
      if (!f || !f.depthGrid || !cal || !cal.xyTable || !cal.xyTable.xy || !tf || !tf.g2w) continue;
      const gw = f.gridW | 0;
      const gh = f.gridH | 0;
      const ar = f.activeRect || [0, 0, gw, gh];
      const rx0 = Math.max(0, ar[0] | 0);
      const ry0 = Math.max(0, ar[1] | 0);
      const rw = Math.min(gw - rx0, ar[2] | 0);
      const rh = Math.min(gh - ry0, ar[3] | 0);
      if (rw <= 0 || rh <= 0) continue;

      const xy = cal.xyTable.xy;
      const xyW = cal.xyTable.width | 0;
      const xyH = cal.xyTable.height | 0;
      const su = Math.max(1, f.stepU || 1);
      const sv = Math.max(1, f.stepV || 1);
      const g2w = tf.g2w;
      const dg = f.depthGrid;

      for (let gy = 0; gy < gridN && n < BBOX_CAP; gy++) {
        const v = ry0 + Math.min(rh - 1, Math.floor(((gy + 0.5) * rh) / gridN));
        const iy = Math.min(xyH - 1, Math.max(0, (v * sv + 0.5) | 0));
        const rowOff = v * gw;
        const xyRow = iy * xyW;
        for (let gx = 0; gx < gridN && n < BBOX_CAP; gx++) {
          const u = rx0 + Math.min(rw - 1, Math.floor(((gx + 0.5) * rw) / gridN));
          const zMm = dg[rowOff + u];
          if (zMm < 200 || zMm > 5500) continue;
          const ix = Math.min(xyW - 1, Math.max(0, (u * su + 0.5) | 0));
          const o4 = (xyRow + ix) * 4;
          if (xy[o4 + 2] < 0.5) continue;
          const z = zMm * 0.001;
          const px = xy[o4] * z;
          const py = xy[o4 + 1] * z;
          const wx = g2w[0] * px + g2w[4] * py + g2w[8] * z + g2w[12];
          const wy = g2w[1] * px + g2w[5] * py + g2w[9] * z + g2w[13];
          const wz = g2w[2] * px + g2w[6] * py + g2w[10] * z + g2w[14];
          if (!Number.isFinite(wx) || !Number.isFinite(wy) || !Number.isFinite(wz)) continue;
          _bx[n] = wx; _by[n] = wy; _bz[n] = wz;
          n++;
        }
      }
    }

    if (n < 12) return false;
    const mx = medianOf(_bx, n);
    const my = medianOf(_by, n);
    const mz = medianOf(_bz, n);

    // Stage 7 Connected-Cluster Subject Voxel Lock:
    // Group points into 0.24 m 26-connected 3D grid cells around the spatial
    // median (mx, my, mz). Keeps the primary subject component (+ any large
    // secondary human >= 18% of samples within 1.25 m XZ) while stripping
    // disconnected tripods, lamps, walls, or flying ToF specks that would
    // otherwise bloat the 176x256x176 TSDF volume from ~5 mm to 15 mm/voxel.
    const invCell = 1.0 / BBOX_CELL_M;
    const ox = BBOX_GX >> 1;
    const oy = BBOX_GY >> 1;
    const oz = BBOX_GZ >> 1;
    const sy = BBOX_GX;
    const sz = BBOX_GX * BBOX_GY;
    let touchedN = 0;
    let seedCid = -1;
    let bestSeedD2 = 1e9;

    for (let i = 0; i < n; i++) {
      const dx = _bx[i] - mx;
      const dy = _by[i] - my;
      const dz = _bz[i] - mz;
      const cx = Math.floor(dx * invCell + 0.5) + ox;
      const cy = Math.floor(dy * invCell + 0.5) + oy;
      const cz = Math.floor(dz * invCell + 0.5) + oz;
      if (cx < 0 || cx >= BBOX_GX || cy < 0 || cy >= BBOX_GY || cz < 0 || cz >= BBOX_GZ) continue;
      const cid = cx + cy * sy + cz * sz;
      if (_bGridHead[cid] === -1) _bTouched[touchedN++] = cid;
      _bGridNext[i] = _bGridHead[cid];
      _bGridHead[cid] = i;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < bestSeedD2) {
        bestSeedD2 = d2;
        seedCid = cid;
      }
    }

    let loX = 1e9, loY = 1e9, loZ = 1e9;
    let hiX = -1e9, hiY = -1e9, hiZ = -1e9;
    let kept = 0;

    if (seedCid >= 0) {
      const visitComp = (startCid, markVal) => {
        let qh = 0, qt = 0, compCells = 0, compPts = 0;
        _bBfsQ[qt++] = startCid;
        _bCellState[startCid] = markVal;
        while (qh < qt) {
          const cid = _bBfsQ[qh++];
          _bCompCells[compCells++] = cid;
          for (let p = _bGridHead[cid]; p !== -1; p = _bGridNext[p]) compPts++;
          const cz = Math.floor(cid / sz);
          const rem = cid - cz * sz;
          const cy = Math.floor(rem / sy);
          const cx = rem - cy * sy;
          for (let dz = -1; dz <= 1; dz++) {
            const nz = cz + dz;
            if (nz < 0 || nz >= BBOX_GZ) continue;
            for (let dy = -1; dy <= 1; dy++) {
              const ny = cy + dy;
              if (ny < 0 || ny >= BBOX_GY) continue;
              for (let dx = -1; dx <= 1; dx++) {
                const nx = cx + dx;
                if (nx < 0 || nx >= BBOX_GX) continue;
                const ncid = nx + ny * sy + nz * sz;
                if (_bGridHead[ncid] !== -1 && _bCellState[ncid] === 0) {
                  _bCellState[ncid] = markVal;
                  _bBfsQ[qt++] = ncid;
                }
              }
            }
          }
        }
        return { compCells, compPts };
      };

      // Primary subject component containing the point closest to spatial median.
      visitComp(seedCid, 1);

      // Keep any substantial secondary subject component (>= 18% of points)
      // so two people standing in the capture ring remain fully enclosed.
      const minSecondPts = Math.max(18, Math.floor(n * 0.18));
      for (let t = 0; t < touchedN; t++) {
        const cid = _bTouched[t];
        if (_bCellState[cid] !== 0) continue;
        const { compCells, compPts } = visitComp(cid, 2);
        if (compPts >= minSecondPts) {
          for (let k = 0; k < compCells; k++) _bCellState[_bCompCells[k]] = 1;
        }
      }

      for (let t = 0; t < touchedN; t++) {
        const cid = _bTouched[t];
        if (_bCellState[cid] === 1) {
          for (let p = _bGridHead[cid]; p !== -1; p = _bGridNext[p]) {
            const wx = _bx[p], wy = _by[p], wz = _bz[p];
            if (wx < loX) loX = wx;
            if (wy < loY) loY = wy;
            if (wz < loZ) loZ = wz;
            if (wx > hiX) hiX = wx;
            if (wy > hiY) hiY = wy;
            if (wz > hiZ) hiZ = wz;
            kept++;
          }
        }
        _bGridHead[cid] = -1;
        _bCellState[cid] = 0;
      }
    } else {
      for (let t = 0; t < touchedN; t++) {
        const cid = _bTouched[t];
        _bGridHead[cid] = -1;
        _bCellState[cid] = 0;
      }
    }

    // Safe fallback for sparse synthetic test clouds.
    if (kept < 8) {
      loX = 1e9; loY = 1e9; loZ = 1e9;
      hiX = -1e9; hiY = -1e9; hiZ = -1e9;
      kept = 0;
      for (let i = 0; i < n; i++) {
        const dx = _bx[i] - mx;
        const dy = _by[i] - my;
        const dz = _bz[i] - mz;
        if (dx * dx + dy * dy + dz * dz > 1.35 * 1.35) continue;
        if (_bx[i] < loX) loX = _bx[i];
        if (_by[i] < loY) loY = _by[i];
        if (_bz[i] < loZ) loZ = _bz[i];
        if (_bx[i] > hiX) hiX = _bx[i];
        if (_by[i] > hiY) hiY = _by[i];
        if (_bz[i] > hiZ) hiZ = _bz[i];
        kept++;
      }
    }
    if (kept < 8) return false;

    const pad = 0.085;
    loX -= pad; loY = Math.max(-0.02, loY - pad); loZ -= pad;
    hiX += pad; hiY += pad; hiZ += pad;

    const enforceMin = (lo, hi) => {
      if (hi - lo < 0.45) {
        const mid = 0.5 * (lo + hi);
        return [mid - 0.225, mid + 0.225];
      }
      return [lo, hi];
    };
    [loX, hiX] = enforceMin(loX, hiX);
    [loY, hiY] = enforceMin(loY, hiY);
    [loZ, hiZ] = enforceMin(loZ, hiZ);

    // Measure both spatial-median displacement AND fixed-grid per-pixel depth
    // delta so in-place turns and arm waves are detected even when torso centroid
    // stays stationary (prevents stale CTEX projection & unwarped TSDF smearing).
    let dCount = 0;
    let edgeChurn = 0;
    let validUnion = 0;
    const dtMotionSec = (nowMsVal > 0 && this._lastMotionMs > 0)
      ? (nowMsVal - this._lastMotionMs) * 0.001
      : 0;
    const validDtMotion = dtMotionSec > 0 && dtMotionSec <= 0.35;
    for (let i = 0; i < items.length && i < VOL_MAX_CAMS; i++) {
      const it = items[i];
      const f = it.frame;
      if (!f || !f.depthGrid || !(f.gridW > 0) || !(f.gridH > 0)) continue;
      const gw = f.gridW | 0;
      const gh = f.gridH | 0;
      const dg = f.depthGrid;
      const sid = it.sensorId;
      let prevArr = this._prevDepthSamples.get(sid);
      const hadPrev = Boolean(prevArr && prevArr.length === MOT_GRID_LEN);
      if (!hadPrev) {
        prevArr = new Uint16Array(MOT_GRID_LEN);
        this._prevDepthSamples.set(sid, prevArr);
      }
      let k = 0;
      for (let gy = 0; gy < MOT_GRID_N; gy++) {
        const v = Math.min(gh - 1, Math.floor(((gy + 0.5) / MOT_GRID_N) * gh * 0.84 + gh * 0.08));
        const rowOff = v * gw;
        for (let gx = 0; gx < MOT_GRID_N; gx++) {
          const u = Math.min(gw - 1, Math.floor(((gx + 0.5) / MOT_GRID_N) * gw * 0.76 + gw * 0.12));
          const zNow = dg[rowOff + u];
          const zOld = prevArr[k];
          prevArr[k] = zNow;
          k++;
          if (!hadPrev || !validDtMotion) continue;
          const vNow = zNow >= 250 && zNow <= 5500;
          const vOld = zOld >= 250 && zOld <= 5500;
          if (vNow || vOld) {
            validUnion++;
            if (vNow && vOld) {
              const dz = Math.abs(zNow - zOld);
              if (dz <= 350 && dCount < _mDeltaScratch.length) {
                _mDeltaScratch[dCount++] = dz;
              }
            } else {
              edgeChurn++;
            }
          }
        }
      }
    }
    if (validDtMotion && dCount >= 8) {
      const ds = _mDeltaScratch.subarray(0, dCount);
      ds.sort();
      const p85Mm = ds[Math.min(dCount - 1, Math.floor(dCount * 0.85))];
      const safeDt = Math.max(dtMotionSec, 0.033);
      const zRate = Math.max(0, p85Mm - 5.5) * 0.001 / safeDt;
      const churnFrac = validUnion > 0 ? (edgeChurn / validUnion) : 0;
      const edgeRate = Math.max(0, churnFrac - 0.045) * 3.4;
      this._depthSpeedMps = Math.min(6.0, Math.max(zRate, edgeRate));
    } else {
      this._depthSpeedMps = 0.0;
    }

    if (this._hasCentroid && validDtMotion) {
      const cDisp = Math.hypot(
        mx - this._lastCentroid[0],
        my - this._lastCentroid[1],
        mz - this._lastCentroid[2],
      );
      this._boundsSpeedMps = Math.min(6.0, cDisp / Math.max(dtMotionSec, 0.033));
    } else {
      this._boundsSpeedMps = 0.0;
    }
    this._lastCentroid[0] = mx; this._lastCentroid[1] = my; this._lastCentroid[2] = mz;
    this._hasCentroid = true;
    if (nowMsVal > 0) this._lastMotionMs = nowMsVal;

    if (!this._hasBox) {
      this._boxMin[0] = loX; this._boxMin[1] = loY; this._boxMin[2] = loZ;
      this._boxMax[0] = hiX; this._boxMax[1] = hiY; this._boxMax[2] = hiZ;
      this._prevBoxMin.set(this._boxMin);
      this._prevBoxMax.set(this._boxMax);
      this._hasBox = true;
    } else {
      this._prevBoxMin.set(this._boxMin);
      this._prevBoxMax.set(this._boxMax);
      const shrink = 0.14;
      this._boxMin[0] = loX < this._boxMin[0] ? loX : this._boxMin[0] + (loX - this._boxMin[0]) * shrink;
      this._boxMin[1] = loY < this._boxMin[1] ? loY : this._boxMin[1] + (loY - this._boxMin[1]) * shrink;
      this._boxMin[2] = loZ < this._boxMin[2] ? loZ : this._boxMin[2] + (loZ - this._boxMin[2]) * shrink;
      this._boxMax[0] = hiX > this._boxMax[0] ? hiX : this._boxMax[0] + (hiX - this._boxMax[0]) * shrink;
      this._boxMax[1] = hiY > this._boxMax[1] ? hiY : this._boxMax[1] + (hiY - this._boxMax[1]) * shrink;
      this._boxMax[2] = hiZ > this._boxMax[2] ? hiZ : this._boxMax[2] + (hiZ - this._boxMax[2]) * shrink;
    }
    return true;
  }

  _packCameraUniforms(items, allowCtex) {
    const count = Math.min(items.length, VOL_MAX_CAMS);
    const depthTexs = [this._whiteTex, this._whiteTex, this._whiteTex, this._whiteTex];
    const normalTexs = [this._whiteTex, this._whiteTex, this._whiteTex, this._whiteTex];
    const colorTexs = [this._whiteTex, this._whiteTex, this._whiteTex, this._whiteTex];

    // Detect single-camera dropped frames on hardware-synced rigs (shared
    // frameId spread 1..4) so fresh sibling cameras dominate overlap while the
    // lagging sensor still covers its exclusive blind-spot side cleanly.
    this._uCamFresh.fill(1.0);
    let minFid = Infinity;
    let maxFid = -Infinity;
    let fidCount = 0;
    for (let i = 0; i < count; i++) {
      const fid = items[i].frame && items[i].frame.frameId;
      if (Number.isFinite(fid) && fid > 0) {
        if (fid < minFid) minFid = fid;
        if (fid > maxFid) maxFid = fid;
        fidCount++;
      }
    }
    if (fidCount >= 2 && maxFid > minFid && (maxFid - minFid) <= 4) {
      for (let i = 0; i < count; i++) {
        const fid = items[i].frame && items[i].frame.frameId;
        if (Number.isFinite(fid) && fid > 0 && fid < maxFid) {
          const lag = maxFid - fid;
          const penalty = lag * (0.48 + 0.34 * this._motionFactor);
          this._uCamFresh[i] = Math.max(0.14, 1.0 - penalty);
        }
      }
    }

    for (let i = 0; i < count; i++) {
      const it = items[i];
      const gpu = it.depthGpu;
      const cal = it.calib;
      const d = cal && cal.depth ? cal.depth : null;
      const tf = it.transforms;
      const w2g = m4InvertRigid(tf.g2w);
      const rW2g = m3FromM4(w2g);
      const rG2w = m3FromM4(tf.g2w);
      this._uR_w2g.set(rW2g, i * 9);
      this._uR_g2w.set(rG2w, i * 9);
      this._uT_w2g[i * 3 + 0] = w2g[12];
      this._uT_w2g[i * 3 + 1] = w2g[13];
      this._uT_w2g[i * 3 + 2] = w2g[14];

      this._uSensorPos[i * 3 + 0] = tf.sensorOrigin[0];
      this._uSensorPos[i * 3 + 1] = tf.sensorOrigin[1];
      this._uSensorPos[i * 3 + 2] = tf.sensorOrigin[2];

      const sCol = resolveSensorColorLin(it.style, it.sensorId, it.slotIndex);
      this._uSensorCol[i * 3 + 0] = sCol[0];
      this._uSensorCol[i * 3 + 1] = sCol[1];
      this._uSensorCol[i * 3 + 2] = sCol[2];

      const cMat = it.colorMat;
      const mOff = i * 9;
      if (cMat && cMat.length === 9 && Number.isFinite(cMat[0])) {
        this._uColorMat.set(cMat, mOff);
      } else {
        const gRgb = it.colorGainRgb;
        const gScalar = Number.isFinite(it.colorGain) ? it.colorGain : 1.0;
        const gr = (gRgb && Number.isFinite(gRgb[0])) ? gRgb[0] : gScalar;
        const gg = (gRgb && Number.isFinite(gRgb[1])) ? gRgb[1] : gScalar;
        const gb = (gRgb && Number.isFinite(gRgb[2])) ? gRgb[2] : gScalar;
        this._uColorMat[mOff + 0] = gr; this._uColorMat[mOff + 1] = 0;  this._uColorMat[mOff + 2] = 0;
        this._uColorMat[mOff + 3] = 0;  this._uColorMat[mOff + 4] = gg; this._uColorMat[mOff + 5] = 0;
        this._uColorMat[mOff + 6] = 0;  this._uColorMat[mOff + 7] = 0;  this._uColorMat[mOff + 8] = gb;
      }
      this._uIsIrGray[i] = gpu.isIrGray ? 1.0 : 0.0;

      this._uDepthIntr[i * 4 + 0] = d ? d.fx : 500;
      this._uDepthIntr[i * 4 + 1] = d ? d.fy : 500;
      this._uDepthIntr[i * 4 + 2] = d ? d.cx : gpu.gridW * 0.5;
      this._uDepthIntr[i * 4 + 3] = d ? d.cy : gpu.gridH * 0.5;

      const dd = (d && d.dist) || [];
      this._uDepthDist0[i * 4 + 0] = dd[0] || 0;
      this._uDepthDist0[i * 4 + 1] = dd[1] || 0;
      this._uDepthDist0[i * 4 + 2] = dd[2] || 0;
      this._uDepthDist0[i * 4 + 3] = dd[3] || 0;
      this._uDepthDist1[i * 4 + 0] = dd[4] || 0;
      this._uDepthDist1[i * 4 + 1] = dd[5] || 0;
      this._uDepthDist1[i * 4 + 2] = dd[6] || 0;
      this._uDepthDist1[i * 4 + 3] = dd[7] || 0;

      this._uDepthMeta[i * 4 + 0] = gpu.gridW;
      this._uDepthMeta[i * 4 + 1] = gpu.gridH;
      this._uDepthMeta[i * 4 + 2] = gpu.stepU || 1;
      this._uDepthMeta[i * 4 + 3] = gpu.stepV || 1;

      const currDepth = gpu._depthSlots[gpu._curr];
      depthTexs[i] = (currDepth && currDepth.tex) ? currDepth.tex : this._whiteTex;
      const currNorm = gpu._normalSlots ? gpu._normalSlots[gpu._curr] : null;
      const hasNorm = Boolean(currNorm && currNorm.tex);
      normalTexs[i] = hasNorm ? currNorm.tex : this._whiteTex;
      this._uHasNormal[i] = hasNorm ? 1.0 : 0.0;

      const cSlot = gpu._colorSlots[gpu._curr];
      const hasShutterLockedColor = Boolean(cSlot && cSlot.hasColor && cSlot.tex);
      // Exact 0 ms shutter-locked 1536P CTEX (worker-pool encoded, bit 0x40 set)
      // stays active at full 30 FPS even during fast motion! For legacy recordings
      // without synced CTEX, keep the Schmitt-trigger latch on shutter-locked
      // colorBitmap during movement to prevent 67 ms async-CTEX color trailing.
      const ctexExact = typeof gpu.isCtexExactMatch === 'function' && gpu.isCtexExactMatch();
      const ctexFresh = ctexExact || (typeof gpu.isCtexFresh === 'function'
        ? gpu.isCtexFresh(this._ctexLatched ? 6 : 0)
        : Boolean(gpu._ctex && gpu._ctex.hasColor && gpu._ctex.tex));
      const useCtex = Boolean(
        allowCtex &&
        (ctexExact || this._ctexLatched || !hasShutterLockedColor) &&
        ctexFresh &&
        gpu._ctex && gpu._ctex.hasColor && gpu._ctex.tex &&
        it.g2c && cal && cal.color
      );
      this._uHasCtex[i] = useCtex ? 1.0 : 0.0;
      if (useCtex) {
        const cc = cal.color;
        this._uR_g2c.set(it.g2c.R, i * 9);
        this._uT_g2c[i * 3 + 0] = it.g2c.t[0];
        this._uT_g2c[i * 3 + 1] = it.g2c.t[1];
        this._uT_g2c[i * 3 + 2] = it.g2c.t[2];
        this._uColorIntr[i * 4 + 0] = cc.fx;
        this._uColorIntr[i * 4 + 1] = cc.fy;
        this._uColorIntr[i * 4 + 2] = cc.cx;
        this._uColorIntr[i * 4 + 3] = cc.cy;
        const cd = cc.dist || [];
        this._uColorDist0[i * 4 + 0] = cd[0] || 0;
        this._uColorDist0[i * 4 + 1] = cd[1] || 0;
        this._uColorDist0[i * 4 + 2] = cd[2] || 0;
        this._uColorDist0[i * 4 + 3] = cd[3] || 0;
        this._uColorDist1[i * 4 + 0] = cd[4] || 0;
        this._uColorDist1[i * 4 + 1] = cd[5] || 0;
        this._uColorDist1[i * 4 + 2] = cd[6] || 0;
        this._uColorDist1[i * 4 + 3] = cd[7] || 0;
        this._uColorSize[i * 2 + 0] = cc.w || 1;
        this._uColorSize[i * 2 + 1] = cc.h || 1;
        const cr = gpu._ctexNormCrop || [0, 0, 1, 1];
        this._uColorCrop[i * 4 + 0] = cr[0];
        this._uColorCrop[i * 4 + 1] = cr[1];
        this._uColorCrop[i * 4 + 2] = cr[2];
        this._uColorCrop[i * 4 + 3] = cr[3];
        const sx = gpu._ctex.allocW > 0 ? gpu._ctex.contentW / gpu._ctex.allocW : 1.0;
        const sy = gpu._ctex.allocH > 0 ? gpu._ctex.contentH / gpu._ctex.allocH : 1.0;
        this._uColorUvScale[i * 2 + 0] = sx;
        this._uColorUvScale[i * 2 + 1] = sy;
        this._uColorUvMax[i * 2 + 0] = Math.max(0, (gpu._ctex.contentW - 0.5) / Math.max(gpu._ctex.allocW, 1));
        this._uColorUvMax[i * 2 + 1] = Math.max(0, (gpu._ctex.contentH - 0.5) / Math.max(gpu._ctex.allocH, 1));
        colorTexs[i] = gpu._ctex.tex;
      } else {
        const cSlot = gpu._colorSlots[gpu._curr];
        const crop = (cSlot && cSlot.crop) || [0, 0, gpu.gridW, gpu.gridH];
        this._uColorCrop[i * 4 + 0] = crop[0];
        this._uColorCrop[i * 4 + 1] = crop[1];
        this._uColorCrop[i * 4 + 2] = 1.0 / Math.max(crop[2], 1);
        this._uColorCrop[i * 4 + 3] = 1.0 / Math.max(crop[3], 1);
        const sx = (cSlot && cSlot.allocW > 0) ? cSlot.contentW / cSlot.allocW : 1.0;
        const sy = (cSlot && cSlot.allocH > 0) ? cSlot.contentH / cSlot.allocH : 1.0;
        this._uColorUvScale[i * 2 + 0] = sx;
        this._uColorUvScale[i * 2 + 1] = sy;
        this._uColorUvMax[i * 2 + 0] = cSlot ? Math.max(0, (cSlot.contentW - 0.5) / Math.max(cSlot.allocW, 1)) : 1.0;
        this._uColorUvMax[i * 2 + 1] = cSlot ? Math.max(0, (cSlot.contentH - 0.5) / Math.max(cSlot.allocH, 1)) : 1.0;
        colorTexs[i] = (cSlot && cSlot.hasColor && cSlot.tex) ? cSlot.tex : this._whiteTex;
      }
    }
    return { count, depthTexs, normalTexs, colorTexs };
  }

  /**
   * Build/update the 128x208x128 normal-weighted temporal TSDF + 32x52x32
   * coarse skip grid (ONLY when inputs change) and raymarch the watertight 3D
   * live subject directly into `targetFbo` with exact `gl_FragDepth`.
   * Supports both Desktop HDR FBO and WebXR side-by-side stereo viewports.
   */
  render(items, ctx, opts = DEFAULT_RENDER_OPTIONS, targetFbo = null, buildSig = '') {
    if (!items || items.length < 2 || !ctx) return false;
    if ((opts.shellSeparation ?? 0) > 0.001) return false;
    if (!this._ensureResources(targetFbo)) return false;

    const validItems = [];
    for (let i = 0; i < items.length && validItems.length < VOL_MAX_CAMS; i++) {
      const it = items[i];
      if (it && it.depthGpu && it.depthGpu.hasContent() && it.calib && it.calib.depth && it.transforms) {
        validItems.push(it);
      }
    }
    if (validItems.length < 2) return false;

    const gl = this.gl;
    const allowCtex = opts.meshTextureEnabled !== false && opts.colorMode === 'rgb' && !opts.irMode;
    const radiusPx = Math.max(1, Math.min(32, opts.liveGapRadiusPx ?? 16));
    const memoryOn = opts.liveTemporalMemory !== false;
    const fullSig = `${buildSig}|r${radiusPx}|m${memoryOn ? 1 : 0}`;
    const needRebuild = !this._hasVolume || this._lastBuildSig !== fullSig;

    const nowMsVal = Number.isFinite(ctx.time) ? (ctx.time * 1000) : Date.now();
    let hasPose = this._warp.hasLivePose;
    if (needRebuild) {
      if (!this._updateBounds(validItems, nowMsVal) && !this._hasBox) {
        return false;
      }
      hasPose = Boolean(
        memoryOn && opts.skeletonJoints &&
        this._warp.update(opts.skeletonJoints, ctx.captureMat || null, nowMsVal)
      );
      const peakSpeed = Math.max(
        hasPose ? (this._warp.maxSpeedMps || 0) : 0,
        this._boundsSpeedMps || 0,
        this._depthSpeedMps || 0
      );
      const rawMotion = Math.max(0, Math.min(1, (peakSpeed - 0.28) / 0.44));
      const mAlpha = rawMotion > this._motionFactor ? 0.58 : 0.30;
      this._motionFactor = this._motionFactor + (rawMotion - this._motionFactor) * mAlpha;
      if (this._motionFactor < 0.01) this._motionFactor = 0.0;
      if (this._motionFactor >= 0.12) {
        this._stillFrames = 0;
        this._ctexLatched = false;
      } else if (this._motionFactor <= 0.05) {
        this._stillFrames = Math.min(60, this._stillFrames + 1);
        if (this._stillFrames >= 5) this._ctexLatched = true;
      }
    }

    const packed = this._packCameraUniforms(validItems, allowCtex);

    const vx = ctx.viewportX || 0;
    const vy = ctx.viewportY || 0;
    const W = ctx.viewportW || 1;
    const H = ctx.viewportH || 1;
    const isXr = Boolean(ctx.isXr);

    try {
      gl.disable(gl.SCISSOR_TEST);
      gl.disable(gl.CULL_FACE);
      gl.bindVertexArray(this._fsVao);

      if (needRebuild) {
        const truncM = 0.032 + (radiusPx / 32.0) * 0.022;
        const bridgeDepthM = 0.10 + (radiusPx / 32.0) * 0.28;
        const thinCapM = 0.045 + (radiusPx / 32.0) * 0.035;
        const smoothPasses = radiusPx <= 8 ? 1 : 2;
        this._lastTruncM = truncM;
        this._rebuildCount++;

        const wantCanon = Boolean(
          memoryOn && hasPose && !this._warp.poseJump && this._ensureCanonResources(targetFbo)
        );

        // Pass 0 (Stage 3 Fusion4D): Fuse head-on steady live frames into
        // stationary body-centered canonical 4D geometry + color atlas.
        // Paused during fast motion (_motionFactor > 0.45) so free-running
        // inter-camera skew never smears the canonical memory atlas.
        if (
          wantCanon &&
          (!this._hasCanonData || (this._motionFactor <= 0.45 && (this._canonUpdateCount < 4 || (this._rebuildCount % 2) === 0)))
        ) {
          const prevCIdx = this._canonIdx;
          const nextCIdx = 1 - this._canonIdx;
          const prevCSdf = this._canonSdfVols[prevCIdx];
          const prevCCol = this._canonColVols[prevCIdx];
          const nextCSdf = this._canonSdfVols[nextCIdx];
          const nextCCol = this._canonColVols[nextCIdx];

          gl.disable(gl.DEPTH_TEST);
          gl.depthMask(false);
          gl.disable(gl.BLEND);
          gl.viewport(0, 0, this._canonNx, this._canonNy);
          gl.bindFramebuffer(gl.FRAMEBUFFER, this._canonFbo);
          gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);

          const P0 = this._progCanon;
          gl.useProgram(P0.prog);
          for (let i = 0; i < VOL_MAX_CAMS; i++) {
            gl.activeTexture(gl.TEXTURE0 + i);
            gl.bindTexture(gl.TEXTURE_2D, packed.depthTexs[i]);
            const dName = `uDepthTex${i}`;
            if (P0.u[dName] != null) gl.uniform1i(P0.u[dName], i);

            gl.activeTexture(gl.TEXTURE4 + i);
            gl.bindTexture(gl.TEXTURE_2D, packed.normalTexs[i]);
            const nName = `uNormalTex${i}`;
            if (P0.u[nName] != null) gl.uniform1i(P0.u[nName], 4 + i);

            gl.activeTexture(gl.TEXTURE8 + i);
            gl.bindTexture(gl.TEXTURE_2D, packed.colorTexs[i]);
            const cName = `uColorTex${i}`;
            if (P0.u[cName] != null) gl.uniform1i(P0.u[cName], 8 + i);
          }
          gl.activeTexture(gl.TEXTURE12);
          gl.bindTexture(gl.TEXTURE_3D, prevCSdf);
          if (P0.u.uPrevCanonSdf != null) gl.uniform1i(P0.u.uPrevCanonSdf, 12);

          gl.activeTexture(gl.TEXTURE13);
          gl.bindTexture(gl.TEXTURE_3D, prevCCol);
          if (P0.u.uPrevCanonCol != null) gl.uniform1i(P0.u.uPrevCanonCol, 13);

          if (P0.u.uHasPrevCanon != null) gl.uniform1f(P0.u.uHasPrevCanon, this._hasCanonData ? 1.0 : 0.0);
          if (P0.u.uCamCount != null) gl.uniform1i(P0.u.uCamCount, packed.count);
          if (P0.u.uCanonDim != null) gl.uniform3i(P0.u.uCanonDim, this._canonNx, this._canonNy, this._canonNz);
          if (P0.u.uCanonBoxMin != null) gl.uniform3fv(P0.u.uCanonBoxMin, this._warp.canonBoxMin);
          if (P0.u.uCanonBoxMax != null) gl.uniform3fv(P0.u.uCanonBoxMax, this._warp.canonBoxMax);
          if (P0.u.uTruncM != null) gl.uniform1f(P0.u.uTruncM, truncM);
          if (P0.u.uCanonBoneA != null) gl.uniform4fv(P0.u.uCanonBoneA, this._warp.canonBoneA);
          if (P0.u.uCanonBoneB != null) gl.uniform4fv(P0.u.uCanonBoneB, this._warp.canonBoneB);
          if (P0.u.uFwdBoneMats != null) gl.uniformMatrix4fv(P0.u.uFwdBoneMats, false, this._warp.fwdMats);

          if (P0.u.uR_w2g != null) gl.uniformMatrix3fv(P0.u.uR_w2g, false, this._uR_w2g);
          if (P0.u.uT_w2g != null) gl.uniform3fv(P0.u.uT_w2g, this._uT_w2g);
          if (P0.u.uColorMat != null) gl.uniformMatrix3fv(P0.u.uColorMat, false, this._uColorMat);
          if (P0.u.uDepthIntr != null) gl.uniform4fv(P0.u.uDepthIntr, this._uDepthIntr);
          if (P0.u.uDepthDist0 != null) gl.uniform4fv(P0.u.uDepthDist0, this._uDepthDist0);
          if (P0.u.uDepthDist1 != null) gl.uniform4fv(P0.u.uDepthDist1, this._uDepthDist1);
          if (P0.u.uDepthMeta != null) gl.uniform4fv(P0.u.uDepthMeta, this._uDepthMeta);
          if (P0.u.uHasNormal != null) gl.uniform1fv(P0.u.uHasNormal, this._uHasNormal);
          if (P0.u.uIsIrGray != null) gl.uniform1fv(P0.u.uIsIrGray, this._uIsIrGray);
          if (P0.u.uHasCtex != null) gl.uniform1fv(P0.u.uHasCtex, this._uHasCtex);
          if (P0.u.uR_g2c != null) gl.uniformMatrix3fv(P0.u.uR_g2c, false, this._uR_g2c);
          if (P0.u.uT_g2c != null) gl.uniform3fv(P0.u.uT_g2c, this._uT_g2c);
          if (P0.u.uColorIntr != null) gl.uniform4fv(P0.u.uColorIntr, this._uColorIntr);
          if (P0.u.uColorDist0 != null) gl.uniform4fv(P0.u.uColorDist0, this._uColorDist0);
          if (P0.u.uColorDist1 != null) gl.uniform4fv(P0.u.uColorDist1, this._uColorDist1);
          if (P0.u.uColorSize != null) gl.uniform2fv(P0.u.uColorSize, this._uColorSize);
          if (P0.u.uColorCrop != null) gl.uniform4fv(P0.u.uColorCrop, this._uColorCrop);
          if (P0.u.uColorUvScale != null) gl.uniform2fv(P0.u.uColorUvScale, this._uColorUvScale);
          if (P0.u.uColorUvMax != null) gl.uniform2fv(P0.u.uColorUvMax, this._uColorUvMax);

          for (let z = 0; z < this._canonNz; z++) {
            gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, nextCSdf, 0, z);
            gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, nextCCol, 0, z);
            if (P0.u.uSliceZ != null) gl.uniform1i(P0.u.uSliceZ, z);
            gl.drawArrays(gl.TRIANGLES, 0, 3);
          }

          gl.activeTexture(gl.TEXTURE13);
          gl.bindTexture(gl.TEXTURE_3D, null);
          gl.activeTexture(gl.TEXTURE12);
          gl.bindTexture(gl.TEXTURE_3D, null);
          for (let u = 11; u >= 8; u--) {
            gl.activeTexture(gl.TEXTURE0 + u);
            gl.bindTexture(gl.TEXTURE_2D, null);
          }
          this._canonIdx = nextCIdx;
          this._hasCanonData = true;
          this._canonUpdateCount++;
        }

        const prevIdx = this._rawIdx;
        const nextIdx = 1 - this._rawIdx;
        const prevRawTex = this._rawVols[prevIdx];
        const nextRawTex = this._rawVols[nextIdx];
        const useCanonNow = Boolean(memoryOn && hasPose && this._hasCanonData && this._canonSdfVols[this._canonIdx]);

        // Pass 1: Build normal-weighted bone-warped temporal TSDF into nextRawTex.
        gl.disable(gl.DEPTH_TEST);
        gl.depthMask(false);
        gl.disable(gl.BLEND);
        gl.viewport(0, 0, this._volNx, this._volNy);
        gl.bindFramebuffer(gl.FRAMEBUFFER, this._volFbo);

        const PB = this._progBuild;
        gl.useProgram(PB.prog);
        for (let i = 0; i < VOL_MAX_CAMS; i++) {
          gl.activeTexture(gl.TEXTURE0 + i);
          gl.bindTexture(gl.TEXTURE_2D, packed.depthTexs[i]);
          const dName = `uDepthTex${i}`;
          if (PB.u[dName] != null) gl.uniform1i(PB.u[dName], i);

          gl.activeTexture(gl.TEXTURE4 + i);
          gl.bindTexture(gl.TEXTURE_2D, packed.normalTexs[i]);
          const nName = `uNormalTex${i}`;
          if (PB.u[nName] != null) gl.uniform1i(PB.u[nName], 4 + i);
        }
        gl.activeTexture(gl.TEXTURE8);
        gl.bindTexture(gl.TEXTURE_3D, prevRawTex);
        if (PB.u.uPrevVol != null) gl.uniform1i(PB.u.uPrevVol, 8);
        if (PB.u.uHasPrevVol != null) gl.uniform1f(PB.u.uHasPrevVol, this._hasPrevRaw ? 1.0 : 0.0);
        if (PB.u.uPrevBoxMin != null) gl.uniform3fv(PB.u.uPrevBoxMin, this._prevBoxMin);
        if (PB.u.uPrevBoxMax != null) gl.uniform3fv(PB.u.uPrevBoxMax, this._prevBoxMax);

        gl.activeTexture(gl.TEXTURE9);
        gl.bindTexture(gl.TEXTURE_3D, useCanonNow ? this._canonSdfVols[this._canonIdx] : prevRawTex);
        if (PB.u.uCanonSdfVol != null) gl.uniform1i(PB.u.uCanonSdfVol, 9);
        if (PB.u.uHasCanonVol != null) gl.uniform1f(PB.u.uHasCanonVol, useCanonNow ? 1.0 : 0.0);
        if (PB.u.uHasStepWarp != null) gl.uniform1f(PB.u.uHasStepWarp, (hasPose && this._warp.hasStepWarp) ? 1.0 : 0.0);
        if (PB.u.uCanonBoxMin != null) gl.uniform3fv(PB.u.uCanonBoxMin, this._warp.canonBoxMin);
        if (PB.u.uCanonBoxMax != null) gl.uniform3fv(PB.u.uCanonBoxMax, this._warp.canonBoxMax);
        if (PB.u.uCanonInvDim != null) {
          gl.uniform3f(PB.u.uCanonInvDim, 1.0 / this._canonNx, 1.0 / this._canonNy, 1.0 / this._canonNz);
        }
        if (PB.u.uLiveBoneA != null) gl.uniform4fv(PB.u.uLiveBoneA, this._warp.liveBoneA);
        if (PB.u.uLiveBoneB != null) gl.uniform4fv(PB.u.uLiveBoneB, this._warp.liveBoneB);
        if (PB.u.uStepBackMats != null) gl.uniformMatrix4fv(PB.u.uStepBackMats, false, this._warp.stepBackMats);
        if (PB.u.uInvBoneMats != null) gl.uniformMatrix4fv(PB.u.uInvBoneMats, false, this._warp.invMats);

        if (PB.u.uCamCount != null) gl.uniform1i(PB.u.uCamCount, packed.count);
        if (PB.u.uVolDim != null) gl.uniform3i(PB.u.uVolDim, this._volNx, this._volNy, this._volNz);
        if (PB.u.uBoxMin != null) gl.uniform3fv(PB.u.uBoxMin, this._boxMin);
        if (PB.u.uBoxMax != null) gl.uniform3fv(PB.u.uBoxMax, this._boxMax);
        if (PB.u.uTruncM != null) gl.uniform1f(PB.u.uTruncM, truncM);
        if (PB.u.uBridgeDepthM != null) gl.uniform1f(PB.u.uBridgeDepthM, bridgeDepthM);
        if (PB.u.uThinCapM != null) gl.uniform1f(PB.u.uThinCapM, thinCapM);
        if (PB.u.uMotionFactor != null) gl.uniform1f(PB.u.uMotionFactor, this._motionFactor);
        if (PB.u.uR_w2g != null) gl.uniformMatrix3fv(PB.u.uR_w2g, false, this._uR_w2g);
        if (PB.u.uT_w2g != null) gl.uniform3fv(PB.u.uT_w2g, this._uT_w2g);
        if (PB.u.uDepthIntr != null) gl.uniform4fv(PB.u.uDepthIntr, this._uDepthIntr);
        if (PB.u.uDepthDist0 != null) gl.uniform4fv(PB.u.uDepthDist0, this._uDepthDist0);
        if (PB.u.uDepthDist1 != null) gl.uniform4fv(PB.u.uDepthDist1, this._uDepthDist1);
        if (PB.u.uDepthMeta != null) gl.uniform4fv(PB.u.uDepthMeta, this._uDepthMeta);
        if (PB.u.uHasNormal != null) gl.uniform1fv(PB.u.uHasNormal, this._uHasNormal);
        if (PB.u.uCamFresh != null) gl.uniform1fv(PB.u.uCamFresh, this._uCamFresh);

        for (let z = 0; z < this._volNz; z++) {
          gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, nextRawTex, 0, z);
          if (PB.u.uSliceZ != null) gl.uniform1i(PB.u.uSliceZ, z);
          gl.drawArrays(gl.TRIANGLES, 0, 3);
        }
        // Unbind TEXTURE8 & TEXTURE9 before smooth passes so no stale 3D binding lingers.
        gl.activeTexture(gl.TEXTURE9);
        gl.bindTexture(gl.TEXTURE_3D, null);
        gl.activeTexture(gl.TEXTURE8);
        gl.bindTexture(gl.TEXTURE_3D, null);
        this._rawIdx = nextIdx;
        this._hasPrevRaw = true;

        // Pass 2: Curvature-preserving 3D smooth from nextRawTex -> _workVolA (-> _workVolB).
        const PS = this._progSmooth;
        gl.useProgram(PS.prog);
        if (PS.u.uVolDim != null) gl.uniform3i(PS.u.uVolDim, this._volNx, this._volNy, this._volNz);
        if (PS.u.uSrcVol != null) gl.uniform1i(PS.u.uSrcVol, 0);

        let srcTex = nextRawTex;
        let dstTex = this._workVolA;
        for (let p = 0; p < smoothPasses; p++) {
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_3D, srcTex);
          for (let z = 0; z < this._volNz; z++) {
            gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, dstTex, 0, z);
            if (PS.u.uSliceZ != null) gl.uniform1i(PS.u.uSliceZ, z);
            gl.drawArrays(gl.TRIANGLES, 0, 3);
          }
          srcTex = dstTex;
          dstTex = (dstTex === this._workVolA) ? this._workVolB : this._workVolA;
        }
        this._activeVolTex = srcTex;

        // Pass 3: Exact 4x4x4 Min-SDF coarse skip volume -> _coarseVol.
        const PC = this._progCoarse;
        gl.viewport(0, 0, this._coarseNx, this._coarseNy);
        gl.useProgram(PC.prog);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_3D, this._activeVolTex);
        if (PC.u.uFineVol != null) gl.uniform1i(PC.u.uFineVol, 0);
        if (PC.u.uFineDim != null) gl.uniform3i(PC.u.uFineDim, this._volNx, this._volNy, this._volNz);
        for (let z = 0; z < this._coarseNz; z++) {
          gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, this._coarseVol, 0, z);
          if (PC.u.uSliceZ != null) gl.uniform1i(PC.u.uSliceZ, z);
          gl.drawArrays(gl.TRIANGLES, 0, 3);
        }

        this._hasVolume = true;
        this._lastBuildSig = fullSig;
      }

      // Pass 4: Coarse-skipped raymarch + overlap 3x3 color matrix + hybrid 640x576
      // live ToF normals directly into targetFbo.
      const invVp = m4Invert(ctx.viewProj);
      if (!invVp) return false;

      gl.bindFramebuffer(gl.FRAMEBUFFER, targetFbo);
      gl.viewport(vx, vy, W, H);
      if (isXr) {
        gl.enable(gl.SCISSOR_TEST);
        gl.scissor(vx, vy, W, H);
      }
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.depthMask(true);
      // Stage 6: Sub-pixel silhouette AA blends outer ~1 px grazing fringe
      // cleanly over the studio floor/backdrop while solid interior pixels
      // (aaAlpha == 1.0) remain bit-identical and canvas alpha stays 1.0.
      gl.enable(gl.BLEND);
      gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE);

      const PR = this._progRaymarch;
      gl.useProgram(PR.prog);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_3D, this._activeVolTex);
      if (PR.u.uSdfVol != null) gl.uniform1i(PR.u.uSdfVol, 0);

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_3D, this._coarseVol);
      if (PR.u.uCoarseVol != null) gl.uniform1i(PR.u.uCoarseVol, 1);

      for (let i = 0; i < VOL_MAX_CAMS; i++) {
        gl.activeTexture(gl.TEXTURE2 + i);
        gl.bindTexture(gl.TEXTURE_2D, packed.depthTexs[i]);
        const dName = `uDepthTex${i}`;
        if (PR.u[dName] != null) gl.uniform1i(PR.u[dName], 2 + i);

        gl.activeTexture(gl.TEXTURE6 + i);
        gl.bindTexture(gl.TEXTURE_2D, packed.colorTexs[i]);
        const cName = `uColorTex${i}`;
        if (PR.u[cName] != null) gl.uniform1i(PR.u[cName], 6 + i);

        gl.activeTexture(gl.TEXTURE10 + i);
        gl.bindTexture(gl.TEXTURE_2D, packed.normalTexs[i]);
        const nName = `uNormalTex${i}`;
        if (PR.u[nName] != null) gl.uniform1i(PR.u[nName], 10 + i);
      }

      const useCanonCol = Boolean(
        memoryOn && this._hasCanonData && this._warp.hasLivePose && this._canonColVols[this._canonIdx]
      );
      gl.activeTexture(gl.TEXTURE14);
      gl.bindTexture(gl.TEXTURE_3D, useCanonCol ? this._canonColVols[this._canonIdx] : this._activeVolTex);
      if (PR.u.uCanonColVol != null) gl.uniform1i(PR.u.uCanonColVol, 14);
      if (PR.u.uHasCanonCol != null) gl.uniform1f(PR.u.uHasCanonCol, useCanonCol ? 1.0 : 0.0);
      if (PR.u.uCanonBoxMin != null) gl.uniform3fv(PR.u.uCanonBoxMin, this._warp.canonBoxMin);
      if (PR.u.uCanonBoxMax != null) gl.uniform3fv(PR.u.uCanonBoxMax, this._warp.canonBoxMax);
      if (PR.u.uCanonInvDim != null) {
        gl.uniform3f(PR.u.uCanonInvDim, 1.0 / this._canonNx, 1.0 / this._canonNy, 1.0 / this._canonNz);
      }
      if (PR.u.uLiveBoneA != null) gl.uniform4fv(PR.u.uLiveBoneA, this._warp.liveBoneA);
      if (PR.u.uLiveBoneB != null) gl.uniform4fv(PR.u.uLiveBoneB, this._warp.liveBoneB);
      if (PR.u.uInvBoneMats != null) gl.uniformMatrix4fv(PR.u.uInvBoneMats, false, this._warp.invMats);

      if (PR.u.uCamCount != null) gl.uniform1i(PR.u.uCamCount, packed.count);
      if (PR.u.uViewportOrigin != null) gl.uniform2f(PR.u.uViewportOrigin, vx, vy);
      if (PR.u.uViewport != null) gl.uniform2f(PR.u.uViewport, W, H);
      if (PR.u.uViewProj != null) gl.uniformMatrix4fv(PR.u.uViewProj, false, ctx.viewProj);
      if (PR.u.uInvViewProj != null) gl.uniformMatrix4fv(PR.u.uInvViewProj, false, invVp);
      if (PR.u.uCamPos != null) gl.uniform3f(PR.u.uCamPos, ctx.camPos[0], ctx.camPos[1], ctx.camPos[2]);
      if (PR.u.uBoxMin != null) gl.uniform3fv(PR.u.uBoxMin, this._boxMin);
      if (PR.u.uBoxMax != null) gl.uniform3fv(PR.u.uBoxMax, this._boxMax);
      if (PR.u.uVolInvDim != null) gl.uniform3f(PR.u.uVolInvDim, 1.0 / this._volNx, 1.0 / this._volNy, 1.0 / this._volNz);
      if (PR.u.uCoarseDim != null) gl.uniform3i(PR.u.uCoarseDim, this._coarseNx, this._coarseNy, this._coarseNz);

      const voxX = (this._boxMax[0] - this._boxMin[0]) / (this._volNx - 1);
      const voxY = (this._boxMax[1] - this._boxMin[1]) / (this._volNy - 1);
      const voxZ = (this._boxMax[2] - this._boxMin[2]) / (this._volNz - 1);
      const minVox = Math.min(voxX, voxY, voxZ);
      const fineStepM = Math.max(0.0042, minVox * 0.85);
      const coarseStepM = Math.max(0.015, minVox * (COARSE_DIV - 0.75));
      if (PR.u.uFineStepM != null) gl.uniform1f(PR.u.uFineStepM, fineStepM);
      if (PR.u.uCoarseStepM != null) gl.uniform1f(PR.u.uCoarseStepM, coarseStepM);
      if (PR.u.uTruncM != null) gl.uniform1f(PR.u.uTruncM, this._lastTruncM);
      if (PR.u.uMotionFactor != null) gl.uniform1f(PR.u.uMotionFactor, this._motionFactor);

      const modeMap = { sensor: 0, hologram: 1, rgb: 2, depth: 3, ir: 4 };
      if (PR.u.uColorMode != null) gl.uniform1i(PR.u.uColorMode, modeMap[opts.colorMode] ?? 2);
      const [dMin, dMax] = getDepthRampRange(opts, false);
      if (PR.u.uDepthRangeM != null) gl.uniform2f(PR.u.uDepthRangeM, dMin, dMax);

      if (PR.u.uR_w2g != null) gl.uniformMatrix3fv(PR.u.uR_w2g, false, this._uR_w2g);
      if (PR.u.uT_w2g != null) gl.uniform3fv(PR.u.uT_w2g, this._uT_w2g);
      if (PR.u.uR_g2w != null) gl.uniformMatrix3fv(PR.u.uR_g2w, false, this._uR_g2w);
      if (PR.u.uSensorPos != null) gl.uniform3fv(PR.u.uSensorPos, this._uSensorPos);
      if (PR.u.uSensorCol != null) gl.uniform3fv(PR.u.uSensorCol, this._uSensorCol);
      if (PR.u.uColorMat != null) gl.uniformMatrix3fv(PR.u.uColorMat, false, this._uColorMat);
      if (PR.u.uHasNormal != null) gl.uniform1fv(PR.u.uHasNormal, this._uHasNormal);
      if (PR.u.uCamFresh != null) gl.uniform1fv(PR.u.uCamFresh, this._uCamFresh);
      if (PR.u.uIsIrGray != null) gl.uniform1fv(PR.u.uIsIrGray, this._uIsIrGray);
      if (PR.u.uDepthIntr != null) gl.uniform4fv(PR.u.uDepthIntr, this._uDepthIntr);
      if (PR.u.uDepthDist0 != null) gl.uniform4fv(PR.u.uDepthDist0, this._uDepthDist0);
      if (PR.u.uDepthDist1 != null) gl.uniform4fv(PR.u.uDepthDist1, this._uDepthDist1);
      if (PR.u.uDepthMeta != null) gl.uniform4fv(PR.u.uDepthMeta, this._uDepthMeta);

      if (PR.u.uHasCtex != null) gl.uniform1fv(PR.u.uHasCtex, this._uHasCtex);
      if (PR.u.uR_g2c != null) gl.uniformMatrix3fv(PR.u.uR_g2c, false, this._uR_g2c);
      if (PR.u.uT_g2c != null) gl.uniform3fv(PR.u.uT_g2c, this._uT_g2c);
      if (PR.u.uColorIntr != null) gl.uniform4fv(PR.u.uColorIntr, this._uColorIntr);
      if (PR.u.uColorDist0 != null) gl.uniform4fv(PR.u.uColorDist0, this._uColorDist0);
      if (PR.u.uColorDist1 != null) gl.uniform4fv(PR.u.uColorDist1, this._uColorDist1);
      if (PR.u.uColorSize != null) gl.uniform2fv(PR.u.uColorSize, this._uColorSize);
      if (PR.u.uColorCrop != null) gl.uniform4fv(PR.u.uColorCrop, this._uColorCrop);
      if (PR.u.uColorUvScale != null) gl.uniform2fv(PR.u.uColorUvScale, this._uColorUvScale);
      if (PR.u.uColorUvMax != null) gl.uniform2fv(PR.u.uColorUvMax, this._uColorUvMax);

      bindLightingUniforms(gl, PR.u, ctx.lighting);
      bindDirectOutputUniforms(gl, PR.u, ctx.directOutput, ctx.exposure ?? 1.0);

      gl.drawArrays(gl.TRIANGLES, 0, 3);

      // Pass 5: Grounded 3D Volumetric Soft Floor Shadow on the studio basalt slab
      // whenever the floor is visible and the subject stands near y = 0.
      if (opts.showFloor === true && this._progShadow && this._boxMin[1] < 0.35) {
        const PSH = this._progShadow;
        gl.useProgram(PSH.prog);
        gl.enable(gl.DEPTH_TEST);
        gl.depthFunc(gl.LEQUAL);
        gl.depthMask(false);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.ZERO, gl.SRC_COLOR);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_3D, this._activeVolTex);
        if (PSH.u.uSdfVol != null) gl.uniform1i(PSH.u.uSdfVol, 0);
        if (PSH.u.uViewProj != null) gl.uniformMatrix4fv(PSH.u.uViewProj, false, ctx.viewProj);
        if (PSH.u.uShadowRect != null) {
          gl.uniform4f(
            PSH.u.uShadowRect,
            this._boxMin[0] - 1.25,
            this._boxMin[2] - 1.25,
            this._boxMax[0] + 0.65,
            this._boxMax[2] + 0.65,
          );
        }
        if (PSH.u.uBoxMin != null) gl.uniform3fv(PSH.u.uBoxMin, this._boxMin);
        if (PSH.u.uBoxMax != null) gl.uniform3fv(PSH.u.uBoxMax, this._boxMax);
        if (PSH.u.uVolInvDim != null) {
          gl.uniform3f(PSH.u.uVolInvDim, 1.0 / this._volNx, 1.0 / this._volNy, 1.0 / this._volNz);
        }
        gl.drawArrays(gl.TRIANGLES, 0, 6);

        // Pass 6 (Stage 4C): Subtle honed-basalt floor reflection right on top
        // of the cast diffuse shadow (additive dielectric Fresnel + roughness decay).
        if (this._progReflect && ctx.camPos[1] > 0.04) {
          const PRF = this._progReflect;
          gl.useProgram(PRF.prog);
          gl.enable(gl.DEPTH_TEST);
          gl.depthFunc(gl.LEQUAL);
          gl.depthMask(false);
          gl.enable(gl.BLEND);
          gl.blendFunc(gl.SRC_ALPHA, gl.ONE);

          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_3D, this._activeVolTex);
          if (PRF.u.uSdfVol != null) gl.uniform1i(PRF.u.uSdfVol, 0);

          gl.activeTexture(gl.TEXTURE1);
          gl.bindTexture(gl.TEXTURE_3D, this._coarseVol);
          if (PRF.u.uCoarseVol != null) gl.uniform1i(PRF.u.uCoarseVol, 1);

          for (let i = 0; i < VOL_MAX_CAMS; i++) {
            gl.activeTexture(gl.TEXTURE2 + i);
            gl.bindTexture(gl.TEXTURE_2D, packed.depthTexs[i]);
            const dName = `uDepthTex${i}`;
            if (PRF.u[dName] != null) gl.uniform1i(PRF.u[dName], 2 + i);

            gl.activeTexture(gl.TEXTURE6 + i);
            gl.bindTexture(gl.TEXTURE_2D, packed.colorTexs[i]);
            const cName = `uColorTex${i}`;
            if (PRF.u[cName] != null) gl.uniform1i(PRF.u[cName], 6 + i);
          }

          if (PRF.u.uViewProj != null) gl.uniformMatrix4fv(PRF.u.uViewProj, false, ctx.viewProj);
          if (PRF.u.uShadowRect != null) {
            gl.uniform4f(
              PRF.u.uShadowRect,
              this._boxMin[0] - 1.10,
              this._boxMin[2] - 1.10,
              this._boxMax[0] + 1.10,
              this._boxMax[2] + 1.10,
            );
          }
          if (PRF.u.uCamCount != null) gl.uniform1i(PRF.u.uCamCount, packed.count);
          if (PRF.u.uCamPos != null) gl.uniform3f(PRF.u.uCamPos, ctx.camPos[0], ctx.camPos[1], ctx.camPos[2]);
          if (PRF.u.uBoxMin != null) gl.uniform3fv(PRF.u.uBoxMin, this._boxMin);
          if (PRF.u.uBoxMax != null) gl.uniform3fv(PRF.u.uBoxMax, this._boxMax);
          if (PRF.u.uVolInvDim != null) {
            gl.uniform3f(PRF.u.uVolInvDim, 1.0 / this._volNx, 1.0 / this._volNy, 1.0 / this._volNz);
          }
          if (PRF.u.uCoarseDim != null) gl.uniform3i(PRF.u.uCoarseDim, this._coarseNx, this._coarseNy, this._coarseNz);
          if (PRF.u.uFineStepM != null) gl.uniform1f(PRF.u.uFineStepM, fineStepM);
          if (PRF.u.uCoarseStepM != null) gl.uniform1f(PRF.u.uCoarseStepM, coarseStepM);
          if (PRF.u.uColorMode != null) gl.uniform1i(PRF.u.uColorMode, modeMap[opts.colorMode] ?? 2);
          if (PRF.u.uR_w2g != null) gl.uniformMatrix3fv(PRF.u.uR_w2g, false, this._uR_w2g);
          if (PRF.u.uT_w2g != null) gl.uniform3fv(PRF.u.uT_w2g, this._uT_w2g);
          if (PRF.u.uSensorPos != null) gl.uniform3fv(PRF.u.uSensorPos, this._uSensorPos);
          if (PRF.u.uSensorCol != null) gl.uniform3fv(PRF.u.uSensorCol, this._uSensorCol);
          if (PRF.u.uColorMat != null) gl.uniformMatrix3fv(PRF.u.uColorMat, false, this._uColorMat);
          if (PRF.u.uIsIrGray != null) gl.uniform1fv(PRF.u.uIsIrGray, this._uIsIrGray);
          if (PRF.u.uDepthIntr != null) gl.uniform4fv(PRF.u.uDepthIntr, this._uDepthIntr);
          if (PRF.u.uDepthDist0 != null) gl.uniform4fv(PRF.u.uDepthDist0, this._uDepthDist0);
          if (PRF.u.uDepthDist1 != null) gl.uniform4fv(PRF.u.uDepthDist1, this._uDepthDist1);
          if (PRF.u.uDepthMeta != null) gl.uniform4fv(PRF.u.uDepthMeta, this._uDepthMeta);
          if (PRF.u.uHasCtex != null) gl.uniform1fv(PRF.u.uHasCtex, this._uHasCtex);
          if (PRF.u.uR_g2c != null) gl.uniformMatrix3fv(PRF.u.uR_g2c, false, this._uR_g2c);
          if (PRF.u.uT_g2c != null) gl.uniform3fv(PRF.u.uT_g2c, this._uT_g2c);
          if (PRF.u.uColorIntr != null) gl.uniform4fv(PRF.u.uColorIntr, this._uColorIntr);
          if (PRF.u.uColorDist0 != null) gl.uniform4fv(PRF.u.uColorDist0, this._uColorDist0);
          if (PRF.u.uColorDist1 != null) gl.uniform4fv(PRF.u.uColorDist1, this._uColorDist1);
          if (PRF.u.uColorSize != null) gl.uniform2fv(PRF.u.uColorSize, this._uColorSize);
          if (PRF.u.uColorCrop != null) gl.uniform4fv(PRF.u.uColorCrop, this._uColorCrop);
          if (PRF.u.uColorUvScale != null) gl.uniform2fv(PRF.u.uColorUvScale, this._uColorUvScale);
          if (PRF.u.uColorUvMax != null) gl.uniform2fv(PRF.u.uColorUvMax, this._uColorUvMax);
          bindDirectOutputUniforms(gl, PRF.u, ctx.directOutput, ctx.exposure ?? 1.0);
          gl.drawArrays(gl.TRIANGLES, 0, 6);
        }
      }
      return true;
    } finally {
      gl.bindFramebuffer(gl.FRAMEBUFFER, targetFbo);
      gl.viewport(vx, vy, W, H);
      gl.activeTexture(gl.TEXTURE14);
      gl.bindTexture(gl.TEXTURE_3D, null);
      for (let u = 13; u >= 2; u--) {
        gl.activeTexture(gl.TEXTURE0 + u);
        gl.bindTexture(gl.TEXTURE_2D, null);
      }
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_3D, null);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_3D, null);
      gl.bindTexture(gl.TEXTURE_2D, null);
      restoreDefaultDrawState(gl);
      if (isXr) {
        gl.enable(gl.SCISSOR_TEST);
        gl.scissor(vx, vy, W, H);
      }
    }
  }

  clear() {
    this._hasVolume = false;
    this._hasPrevRaw = false;
    this._hasBox = false;
    this._hasCanonData = false;
    this._canonUpdateCount = 0;
    this._rebuildCount = 0;
    this._lastBuildSig = '';
    this._motionFactor = 0.0;
    this._boundsSpeedMps = 0.0;
    this._depthSpeedMps = 0.0;
    this._prevDepthSamples.clear();
    this._stillFrames = 0;
    this._ctexLatched = false;
    this._hasCentroid = false;
    this._lastMotionMs = 0;
    if (this._warp) this._warp.clear();
  }

  dispose() {
    if (this._disposed) return;
    this._disposeCanonResources();
    const gl = this.gl;
    if (gl) {
      if (this._volFbo) gl.deleteFramebuffer(this._volFbo);
      if (this._rawVols[0]) gl.deleteTexture(this._rawVols[0]);
      if (this._rawVols[1]) gl.deleteTexture(this._rawVols[1]);
      if (this._workVolA) gl.deleteTexture(this._workVolA);
      if (this._workVolB) gl.deleteTexture(this._workVolB);
      if (this._coarseVol) gl.deleteTexture(this._coarseVol);
      if (this._whiteTex) gl.deleteTexture(this._whiteTex);
      if (this._progBuild && this._progBuild.prog) gl.deleteProgram(this._progBuild.prog);
      if (this._progSmooth && this._progSmooth.prog) gl.deleteProgram(this._progSmooth.prog);
      if (this._progCoarse && this._progCoarse.prog) gl.deleteProgram(this._progCoarse.prog);
      if (this._progRaymarch && this._progRaymarch.prog) gl.deleteProgram(this._progRaymarch.prog);
      if (this._progShadow && this._progShadow.prog) gl.deleteProgram(this._progShadow.prog);
      if (this._progReflect && this._progReflect.prog) gl.deleteProgram(this._progReflect.prog);
      if (this._fsVao) gl.deleteVertexArray(this._fsVao);
    }
    this._volFbo = null;
    this._rawVols = [null, null];
    this._workVolA = null;
    this._workVolB = null;
    this._coarseVol = null;
    this._activeVolTex = null;
    this._whiteTex = null;
    this._progBuild = null;
    this._progSmooth = null;
    this._progCoarse = null;
    this._progRaymarch = null;
    this._progShadow = null;
    this._progReflect = null;
    this._fsVao = null;
    this._hasVolume = false;
    this._hasPrevRaw = false;
    this._disposed = true;
  }
}
