// Volumetric counterfactual clone renderer ("parallel paths of what you would have done").
// Snapshots a real captured subject point cloud + pose at fork time, computes 6-zone
// anatomical soft skinning weights (from COCO-17 3D skeleton or automatic height/lateral
// fallback), and animates 1..3 parallel clones via GPU linear blend skinning with zero
// per-frame GL buffer churn.

import {
  clamp,
  v3IsFinite,
} from './math3d.js';
import {
  createDynamicBuffer,
  createProgram,
  deleteDynamicBuffer,
  restoreDefaultDrawState,
  uploadDynamicBuffer,
} from './gl_utils.js';
import {
  COMMON_MATH,
  DEFAULT_LIGHTING,
  DIRECT_OUT_GLSL,
  HEADER,
  LIGHTING_GLSL,
  bindDirectOutputUniforms,
  bindLightingUniforms,
} from './shader_common.js';
import { srgbToLin3 } from './palette.js';

export const BODY_ZONES = Object.freeze({
  TORSO: 0,
  HEAD: 1,
  LEFT_ARM: 2,
  RIGHT_ARM: 3,
  LEFT_LEG: 4,
  RIGHT_LEG: 5,
});

export const BODY_ZONE_COUNT = 6;
export const MAX_CLONE_POINTS = 24000;
export const MAX_CLONES = 3;

export const BRANCH_STYLES = Object.freeze([
  'diverge_left',
  'diverge_right',
  'pause_look_back',
  'walk_past',
]);

export const CLONE_BLEND_STYLES = Object.freeze({
  real: 0,
  hologram: 1,
  dissolve: 2,
});

export const CLONE_BLEND_STYLE_NAMES = Object.freeze([
  'real',
  'hologram',
  'dissolve',
]);

// Distinct linear HDR timeline accents for clones 0..2 (cyan, amber, mint).
const CLONE_TINTS_LINEAR = Object.freeze([
  Object.freeze(srgbToLin3([0.28, 0.88, 1.0])),
  Object.freeze(srgbToLin3([1.0, 0.72, 0.30])),
  Object.freeze(srgbToLin3([0.38, 0.96, 0.72])),
]);

const DEFAULT_FORK_STYLES = Object.freeze([
  'diverge_left',
  'diverge_right',
  'pause_look_back',
]);

// ---------------------------------------------------------------------------
// GLSL ES 3.00 shaders for GPU 6-zone linear blend skinned parallel clones
// ---------------------------------------------------------------------------

export const PARALLEL_CLONE_VS = `${HEADER}
${COMMON_MATH}

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aRgb;
layout(location = 2) in vec4 aWeightsA; // x=torso, y=head, z=leftArm, w=rightArm
layout(location = 3) in vec2 aWeightsB; // x=leftLeg, y=rightLeg

uniform mat4 uViewProj;
uniform vec3 uCamPos;
uniform mat4 uZoneMats[6];
uniform vec3 uCloneTint;
uniform int uBlendStyle; // 0=real, 1=hologram, 2=dissolve
uniform float uOpacity;
uniform float uDissolve;
uniform float uAgeSec;
uniform float uTime;
uniform float uPointSize;
uniform float uProjScale;
uniform float uDpr;
uniform float uMaxPointSize;
uniform float uCloneSeed;
uniform float uHasRgb;

out vec3 vColor;
out vec3 vWorldPos;
out float vAlpha;
out vec2 vMeta; // x=styleFloat, y=emberMix

void main() {
  gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
  gl_PointSize = 0.0;
  vColor = vec3(0.0);
  vWorldPos = vec3(0.0);
  vAlpha = 0.0;
  vMeta = vec2(float(uBlendStyle), 0.0);

  if (uOpacity <= 0.002) {
    return;
  }

  vec4 p0 = vec4(aPos, 1.0);
  vec3 wp =
    (uZoneMats[0] * p0).xyz * aWeightsA.x +
    (uZoneMats[1] * p0).xyz * aWeightsA.y +
    (uZoneMats[2] * p0).xyz * aWeightsA.z +
    (uZoneMats[3] * p0).xyz * aWeightsA.w +
    (uZoneMats[4] * p0).xyz * aWeightsB.x +
    (uZoneMats[5] * p0).xyz * aWeightsB.y;

  float h = hash21(vec2(
    float(gl_VertexID & 1023) * 0.73 + uCloneSeed * 19.3,
    float((gl_VertexID >> 10) & 1023) * 1.17 + uCloneSeed * 7.1
  ));

  float emberMix = 0.0;
  float alpha = uOpacity;

  if (uBlendStyle == 2) {
    float thr = clamp(uDissolve, 0.0, 1.0);
    float evap = clamp((thr - h * 0.85) / 0.22, 0.0, 1.0);
    if (evap >= 0.995) {
      return;
    }
    float drift = evap * evap;
    wp.y += drift * 0.55;
    wp.x += cos(h * 43.0 + uAgeSec * 1.8) * drift * 0.14;
    wp.z += sin(h * 43.0 + uAgeSec * 1.8) * drift * 0.14;
    emberMix = smoothstep(0.05, 0.75, evap);
    alpha *= (1.0 - evap);
  }

  vec4 clip = uViewProj * vec4(wp, 1.0);
  if (clip.w <= 0.03) {
    return;
  }
  gl_Position = clip;

  vec3 linRgb = (uHasRgb > 0.5) ? srgbToLinear(aRgb) : uCloneTint;
  float luma = dot(linRgb, vec3(0.2126, 0.7152, 0.0722));

  vec3 col;
  if (uBlendStyle == 0) {
    // Real volumetric duplicate with subtle timeline rim hint.
    vec3 rimHint = uCloneTint * (0.14 + 0.10 * smoothstep(0.0, 1.8, wp.y));
    col = mix(linRgb, linRgb * 0.92 + rimHint, 0.28);
  } else if (uBlendStyle == 1) {
    // Hologram: scanlines + upward energy sweep + luminous clone tint.
    float scan = 0.86 + 0.14 * sin(wp.y * 38.0 - uTime * 3.0 + uCloneSeed * 2.1);
    float bandPos = fract(wp.y * 0.45 - uTime * 0.22 + uCloneSeed * 0.37) - 0.5;
    float band = exp(-(bandPos * bandPos) / 0.0045);
    vec3 baseCol = mix(uCloneTint * (0.42 + 0.95 * sqrt(max(luma, 0.01))), linRgb, 0.24);
    col = baseCol * (scan * 1.15) + mix(uCloneTint, vec3(1.0), 0.48) * (band * 0.55);
    alpha *= 0.62;
  } else {
    // Dissolve: begins real and turns into glowing timeline embers as it evaporates.
    vec3 emberCol = mix(uCloneTint * 1.85, vec3(1.0, 0.96, 0.90), 0.35);
    col = mix(linRgb, emberCol, emberMix);
  }

  float worldDiam = (uBlendStyle == 1) ? 0.0072 : 0.0064;
  float basePx = (worldDiam * uProjScale / max(clip.w, 0.22) + 0.85 * uDpr) * max(uPointSize, 0.1);
  if (uBlendStyle == 2 && emberMix > 0.01) {
    basePx *= mix(1.0, 1.35, emberMix);
  }
  float maxPx = min(18.0 * max(1.0, uPointSize) * uDpr, uMaxPointSize);
  float minPx = min(1.8 * uDpr, maxPx);

  gl_PointSize = clamp(basePx, minPx, maxPx);
  vColor = sanitizeHdr(col);
  vWorldPos = wp;
  vAlpha = sanitizeScalar(alpha, 1.0);
  vMeta = vec2(float(uBlendStyle), emberMix);
}
`;

export const PARALLEL_CLONE_FS = `${HEADER}
${COMMON_MATH}
${LIGHTING_GLSL}
${DIRECT_OUT_GLSL}

uniform vec3 uCamPos;

in vec3 vColor;
in vec3 vWorldPos;
in float vAlpha;
in vec2 vMeta;

out vec4 fragColor;

void main() {
  if (vAlpha <= 0.002) discard;
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(c, c);
  if (r2 > 1.0) discard;

  int style = int(vMeta.x + 0.5);
  vec3 toCam = safeNormalize(uCamPos - vWorldPos, vec3(0.0, 0.0, 1.0));
  float dome = mix(1.12, 0.68, r2);
  float edge = 1.0 - smoothstep(0.45, 1.0, r2);

  if (style == 1) {
    // Additive volumetric hologram disc.
    float glow = exp(-r2 * 3.4) * (1.0 - r2);
    float a = sanitizeScalar(vAlpha * glow, 1.0);
    float gain = uRoomBrightness * evalRoomFactor() + evalSpotAndFlash(vWorldPos, toCam);
    fragColor = vec4(encodeAdditiveColor(vColor * (a * gain)), a);
  } else {
    // Real or dissolve alpha-blended volumetric point.
    float a = sanitizeScalar(vAlpha * edge, 1.0);
    if (a <= 0.002) discard;
    vec3 lit = applyCaptureLighting(vColor * dome, vWorldPos, toCam, 0.72);
    vec3 col = mix(lit, vColor * (1.35 * dome), vMeta.y);
    fragColor = vec4(encodeSceneColor(col), a);
  }
}
`;

// ---------------------------------------------------------------------------
// Pure math utilities (exported for unit tests and zero-alloc animation)
// ---------------------------------------------------------------------------

function smooth01(x) {
  if (x <= 0.0) return 0.0;
  if (x >= 1.0) return 1.0;
  return x * x * (3.0 - 2.0 * x);
}

function smoothstepRange(edge0, edge1, x) {
  const span = edge1 - edge0;
  if (span <= 1e-9) return x >= edge1 ? 1.0 : 0.0;
  return smooth01((x - edge0) / span);
}

// Smooth ramp integral: r(0) = 0, r'(0) = 0, r'(t) -> 1 as t grows.
function smoothRampIntegral(t, tau) {
  if (t <= 0.0) return 0.0;
  return t - tau * (1.0 - Math.exp(-t / tau));
}

function distSqPointToSegment(px, py, pz, ax, ay, az, bx, by, bz) {
  const abx = bx - ax;
  const aby = by - ay;
  const abz = bz - az;
  const abLen2 = abx * abx + aby * aby + abz * abz;
  let t = 0.0;
  if (abLen2 > 1e-10) {
    t = ((px - ax) * abx + (py - ay) * aby + (pz - az) * abz) / abLen2;
    if (t < 0.0) t = 0.0;
    else if (t > 1.0) t = 1.0;
  }
  const dx = px - (ax + abx * t);
  const dy = py - (ay + aby * t);
  const dz = pz - (az + abz * t);
  return dx * dx + dy * dy + dz * dz;
}

function readJointPoint(joints, id) {
  if (!joints) return null;
  let raw = null;
  if (joints instanceof Map) {
    raw = joints.get(id) ?? joints.get(String(id));
  } else if (Array.isArray(joints)) {
    raw = joints[id];
  } else if (typeof joints === 'object') {
    raw = joints[id] ?? joints[String(id)];
  }
  if (!raw) return null;
  if (Array.isArray(raw) || ArrayBuffer.isView(raw)) {
    if (raw.length < 3) return null;
    const x = raw[0], y = raw[1], z = raw[2];
    const conf = raw.length >= 4 && Number.isFinite(raw[3]) ? raw[3] : 1.0;
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z) || conf <= 0.0) {
      return null;
    }
    return [x, y, z];
  }
  if (typeof raw === 'object' && Number.isFinite(raw.x) && Number.isFinite(raw.y) && Number.isFinite(raw.z)) {
    if (Number.isFinite(raw.conf) && raw.conf <= 0.0) return null;
    return [raw.x, raw.y, raw.z];
  }
  return null;
}

function unwrapSkeletonJoints(skeleton) {
  if (!skeleton) return null;
  if (skeleton.joints) return skeleton.joints;
  return skeleton;
}

function mid3(a, b) {
  return [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5];
}

function lerp3(a, b, t) {
  return [
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
    a[2] + (b[2] - a[2]) * t,
  ];
}

function extractCoco17Skeleton(skeleton) {
  const joints = unwrapSkeletonJoints(skeleton);
  if (!joints) return null;
  // COCO-17 indices:
  // 0 nose, 1/2 eyes, 3/4 ears, 5/6 L/R shoulder, 7/8 L/R elbow,
  // 9/10 L/R wrist, 11/12 L/R hip, 13/14 L/R knee, 15/16 L/R ankle.
  const lSh = readJointPoint(joints, 5);
  const rSh = readJointPoint(joints, 6);
  const lHip = readJointPoint(joints, 11);
  const rHip = readJointPoint(joints, 12);
  if (!lSh || !rSh || !lHip || !rHip) return null;

  const nose = readJointPoint(joints, 0);
  const lEar = readJointPoint(joints, 3);
  const rEar = readJointPoint(joints, 4);
  const lElb = readJointPoint(joints, 7);
  const rElb = readJointPoint(joints, 8);
  const lWri = readJointPoint(joints, 9);
  const rWri = readJointPoint(joints, 10);
  const lKne = readJointPoint(joints, 13);
  const rKne = readJointPoint(joints, 14);
  const lAnk = readJointPoint(joints, 15);
  const rAnk = readJointPoint(joints, 16);

  const shoulderMid = mid3(lSh, rSh);
  const pelvis = mid3(lHip, rHip);
  const torsoLen = Math.max(
    Math.hypot(shoulderMid[0] - pelvis[0], shoulderMid[1] - pelvis[1], shoulderMid[2] - pelvis[2]),
    0.25
  );
  const headCenter = nose || (lEar && rEar ? mid3(lEar, rEar) : [shoulderMid[0], shoulderMid[1] + torsoLen * 0.44, shoulderMid[2]]);
  const neck = lerp3(shoulderMid, headCenter, 0.35);

  // Infer heading from shoulder vector (lSh - rSh points along subject's left).
  const lx = lSh[0] - rSh[0];
  const lz = lSh[2] - rSh[2];
  let heading = null;
  const lLen = Math.hypot(lx, lz);
  if (lLen > 0.05) {
    // Subject left = (cos(yaw), 0, -sin(yaw)) -> fwd = cross(left, up) = (-lz, 0, lx).
    const fx = -lz / lLen;
    const fz = lx / lLen;
    // If nose exists, verify forward agrees with nose relative to shoulderMid.
    if (nose) {
      const nx = nose[0] - shoulderMid[0];
      const nz = nose[2] - shoulderMid[2];
      const dot = fx * nx + fz * nz;
      heading = dot < -0.02 ? Math.atan2(-fx, -fz) : Math.atan2(fx, fz);
    } else {
      heading = Math.atan2(fx, fz);
    }
  }

  return {
    shoulderMid,
    pelvis,
    neck,
    headCenter,
    headTop: [headCenter[0], headCenter[1] + torsoLen * 0.24, headCenter[2]],
    lSh,
    rSh,
    lElb: lElb || [lSh[0], lSh[1] - torsoLen * 0.52, lSh[2]],
    rElb: rElb || [rSh[0], rSh[1] - torsoLen * 0.52, rSh[2]],
    lWri: lWri || (lElb ? [lElb[0], lElb[1] - torsoLen * 0.46, lElb[2]] : [lSh[0], lSh[1] - torsoLen * 0.95, lSh[2]]),
    rWri: rWri || (rElb ? [rElb[0], rElb[1] - torsoLen * 0.46, rElb[2]] : [rSh[0], rSh[1] - torsoLen * 0.95, rSh[2]]),
    lHip,
    rHip,
    lKne: lKne || [lHip[0], lHip[1] - torsoLen * 0.78, lHip[2]],
    rKne: rKne || [rHip[0], rHip[1] - torsoLen * 0.78, rHip[2]],
    lAnk: lAnk || (lKne ? [lKne[0], Math.max(0.04, lKne[1] - torsoLen * 0.78), lKne[2]] : [lHip[0], 0.06, lHip[2]]),
    rAnk: rAnk || (rKne ? [rKne[0], Math.max(0.04, rKne[1] - torsoLen * 0.78), rKne[2]] : [rHip[0], 0.06, rHip[2]]),
    torsoLen,
    heading,
  };
}

/**
 * Deterministic stratified subsampling of a captured point cloud up to maxPoints.
 * Skips non-finite vertices while preserving spatial coverage and RGB alignment.
 */
export function subsamplePointCloud(
  positions,
  rgb,
  count,
  maxPoints = MAX_CLONE_POINTS,
  outPos = null,
  outRgb = null
) {
  const srcCount = Math.max(0, count | 0);
  const cap = Math.max(1, maxPoints | 0);
  if (!positions || srcCount === 0 || positions.length < srcCount * 3) {
    return {
      positions: outPos ? outPos.subarray(0, 0) : new Float32Array(0),
      rgb: null,
      count: 0,
      hasRgb: false,
    };
  }

  const target = Math.min(srcCount, cap);
  const hasRgb = Boolean(rgb && rgb.length >= srcCount * 3);
  const dstPos = outPos && outPos.length >= target * 3 ? outPos : new Float32Array(target * 3);
  const dstRgb = hasRgb
    ? (outRgb && outRgb.length >= target * 3 ? outRgb : new Uint8Array(target * 3))
    : null;

  let written = 0;
  if (srcCount <= cap) {
    for (let i = 0; i < srcCount; i++) {
      const s3 = i * 3;
      const x = positions[s3];
      const y = positions[s3 + 1];
      const z = positions[s3 + 2];
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
      const d3 = written * 3;
      dstPos[d3] = x;
      dstPos[d3 + 1] = y;
      dstPos[d3 + 2] = z;
      if (dstRgb) {
        dstRgb[d3] = rgb[s3];
        dstRgb[d3 + 1] = rgb[s3 + 1];
        dstRgb[d3 + 2] = rgb[s3 + 2];
      }
      written++;
    }
  } else {
    const step = srcCount / target;
    for (let i = 0; i < target; i++) {
      const idx = Math.min(srcCount - 1, Math.floor((i + 0.5) * step));
      const s3 = idx * 3;
      const x = positions[s3];
      const y = positions[s3 + 1];
      const z = positions[s3 + 2];
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
      const d3 = written * 3;
      dstPos[d3] = x;
      dstPos[d3 + 1] = y;
      dstPos[d3 + 2] = z;
      if (dstRgb) {
        dstRgb[d3] = rgb[s3];
        dstRgb[d3 + 1] = rgb[s3 + 1];
        dstRgb[d3 + 2] = rgb[s3 + 2];
      }
      written++;
    }
  }

  return {
    positions: dstPos.subarray(0, written * 3),
    rgb: dstRgb ? dstRgb.subarray(0, written * 3) : null,
    count: written,
    hasRgb: Boolean(dstRgb),
  };
}

/**
 * Compute per-vertex soft 6-zone anatomical skinning weights:
 * [TORSO, HEAD, LEFT_ARM, RIGHT_ARM, LEFT_LEG, RIGHT_LEG].
 * Works both WITH a 3D COCO-17 skeleton (capsule affinity skinning) and WITHOUT
 * a skeleton (automatic height/lateral anatomical partition fallback).
 */
export function computeBodyZoneWeights(positions, count, opts = {}) {
  const n = Math.max(0, count | 0);
  const outWeights = opts.outWeights && opts.outWeights.length >= n * BODY_ZONE_COUNT
    ? opts.outWeights
    : new Float32Array(n * BODY_ZONE_COUNT);

  // Measure cloud bounds and centroid.
  let sumX = 0.0, sumY = 0.0, sumZ = 0.0;
  let validN = 0;
  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    const x = positions[i3], y = positions[i3 + 1], z = positions[i3 + 2];
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
    sumX += x;
    sumY += y;
    sumZ += z;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    validN++;
  }

  const meanC = validN > 0 ? [sumX / validN, sumY / validN, sumZ / validN] : [0.0, 0.9, 0.0];
  const centroid = v3IsFinite(opts.centroid)
    ? [opts.centroid[0], opts.centroid[1], opts.centroid[2]]
    : meanC;
  if (!Number.isFinite(minY)) minY = Math.max(0.0, centroid[1] - 0.85);
  if (!Number.isFinite(maxY)) maxY = centroid[1] + 0.85;
  const height = Math.max(maxY - minY, 0.40);

  const skel = extractCoco17Skeleton(opts.skeleton);
  const heading = Number.isFinite(opts.heading)
    ? opts.heading
    : (skel && Number.isFinite(skel.heading) ? skel.heading : 0.0);

  const leftX = Math.cos(heading);
  const leftZ = -Math.sin(heading);

  if (skel) {
    // Mode A: 3D skeleton capsule soft skinning.
    const hScale = clamp(skel.torsoLen / 0.50, 0.55, 1.50);
    const invSigma2 = 1.0 / (0.095 * hScale * 0.095 * hScale);

    const rTorso = 0.145 * hScale;
    const rHead = 0.115 * hScale;
    const rArm = 0.068 * hScale;
    const rLeg = 0.088 * hScale;

    const pivots = [
      skel.pelvis,
      skel.neck,
      skel.lSh,
      skel.rSh,
      skel.lHip,
      skel.rHip,
    ];
    const rootY = Math.min(minY, skel.lAnk[1], skel.rAnk[1]);
    const rootOrigin = [skel.pelvis[0], Math.max(0.0, rootY), skel.pelvis[2]];

    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      const x = positions[i3], y = positions[i3 + 1], z = positions[i3 + 2];
      const o = i * BODY_ZONE_COUNT;
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
        outWeights[o] = 1.0;
        outWeights[o + 1] = 0.0;
        outWeights[o + 2] = 0.0;
        outWeights[o + 3] = 0.0;
        outWeights[o + 4] = 0.0;
        outWeights[o + 5] = 0.0;
        continue;
      }

      // 0: Torso (spine + shoulder bar + hip bar)
      const d2Spine = distSqPointToSegment(
        x, y, z,
        skel.pelvis[0], skel.pelvis[1], skel.pelvis[2],
        skel.shoulderMid[0], skel.shoulderMid[1], skel.shoulderMid[2]
      );
      const d2ShBar = distSqPointToSegment(
        x, y, z,
        skel.lSh[0], skel.lSh[1], skel.lSh[2],
        skel.rSh[0], skel.rSh[1], skel.rSh[2]
      );
      const d2HipBar = distSqPointToSegment(
        x, y, z,
        skel.lHip[0], skel.lHip[1], skel.lHip[2],
        skel.rHip[0], skel.rHip[1], skel.rHip[2]
      );
      const dTorso = Math.max(0.0, Math.sqrt(Math.min(d2Spine, d2ShBar, d2HipBar)) - rTorso);

      // 1: Head
      const d2Head = distSqPointToSegment(
        x, y, z,
        skel.neck[0], skel.neck[1], skel.neck[2],
        skel.headTop[0], skel.headTop[1], skel.headTop[2]
      );
      const dHead = Math.max(0.0, Math.sqrt(d2Head) - rHead);

      // 2: Left arm
      const d2LA1 = distSqPointToSegment(
        x, y, z,
        skel.lSh[0], skel.lSh[1], skel.lSh[2],
        skel.lElb[0], skel.lElb[1], skel.lElb[2]
      );
      const d2LA2 = distSqPointToSegment(
        x, y, z,
        skel.lElb[0], skel.lElb[1], skel.lElb[2],
        skel.lWri[0], skel.lWri[1], skel.lWri[2]
      );
      const dLA = Math.max(0.0, Math.sqrt(Math.min(d2LA1, d2LA2)) - rArm);

      // 3: Right arm
      const d2RA1 = distSqPointToSegment(
        x, y, z,
        skel.rSh[0], skel.rSh[1], skel.rSh[2],
        skel.rElb[0], skel.rElb[1], skel.rElb[2]
      );
      const d2RA2 = distSqPointToSegment(
        x, y, z,
        skel.rElb[0], skel.rElb[1], skel.rElb[2],
        skel.rWri[0], skel.rWri[1], skel.rWri[2]
      );
      const dRA = Math.max(0.0, Math.sqrt(Math.min(d2RA1, d2RA2)) - rArm);

      // 4: Left leg
      const d2LL1 = distSqPointToSegment(
        x, y, z,
        skel.lHip[0], skel.lHip[1], skel.lHip[2],
        skel.lKne[0], skel.lKne[1], skel.lKne[2]
      );
      const d2LL2 = distSqPointToSegment(
        x, y, z,
        skel.lKne[0], skel.lKne[1], skel.lKne[2],
        skel.lAnk[0], skel.lAnk[1], skel.lAnk[2]
      );
      const dLL = Math.max(0.0, Math.sqrt(Math.min(d2LL1, d2LL2)) - rLeg);

      // 5: Right leg
      const d2RL1 = distSqPointToSegment(
        x, y, z,
        skel.rHip[0], skel.rHip[1], skel.rHip[2],
        skel.rKne[0], skel.rKne[1], skel.rKne[2]
      );
      const d2RL2 = distSqPointToSegment(
        x, y, z,
        skel.rKne[0], skel.rKne[1], skel.rKne[2],
        skel.rAnk[0], skel.rAnk[1], skel.rAnk[2]
      );
      const dRL = Math.max(0.0, Math.sqrt(Math.min(d2RL1, d2RL2)) - rLeg);

      const w0 = Math.exp(-dTorso * dTorso * invSigma2);
      const w1 = Math.exp(-dHead * dHead * invSigma2);
      const w2 = Math.exp(-dLA * dLA * invSigma2);
      const w3 = Math.exp(-dRA * dRA * invSigma2);
      const w4 = Math.exp(-dLL * dLL * invSigma2);
      const w5 = Math.exp(-dRL * dRL * invSigma2);

      const sum = w0 + w1 + w2 + w3 + w4 + w5;
      if (sum > 1e-12) {
        const inv = 1.0 / sum;
        outWeights[o] = w0 * inv;
        outWeights[o + 1] = w1 * inv;
        outWeights[o + 2] = w2 * inv;
        outWeights[o + 3] = w3 * inv;
        outWeights[o + 4] = w4 * inv;
        outWeights[o + 5] = w5 * inv;
      } else {
        outWeights[o] = 1.0;
        outWeights[o + 1] = 0.0;
        outWeights[o + 2] = 0.0;
        outWeights[o + 3] = 0.0;
        outWeights[o + 4] = 0.0;
        outWeights[o + 5] = 0.0;
      }
    }

    return {
      weights: outWeights.subarray(0, n * BODY_ZONE_COUNT),
      pivots,
      rootOrigin,
      bounds: { minY, maxY, height, centroid },
      heading,
      usedSkeleton: true,
    };
  }

  // Mode B: Automatic height/lateral anatomical partition fallback (no skeleton).
  const cx = centroid[0];
  const cz = centroid[2];
  const shoulderHalf = clamp(0.14 * height, 0.14, 0.28);
  const hipHalf = clamp(0.065 * height, 0.06, 0.14);

  const pivots = [
    [cx, minY + 0.54 * height, cz],                                             // 0: TORSO
    [cx, minY + 0.84 * height, cz],                                             // 1: HEAD
    [cx + leftX * shoulderHalf, minY + 0.80 * height, cz + leftZ * shoulderHalf], // 2: LEFT_ARM
    [cx - leftX * shoulderHalf, minY + 0.80 * height, cz - leftZ * shoulderHalf], // 3: RIGHT_ARM
    [cx + leftX * hipHalf, minY + 0.50 * height, cz + leftZ * hipHalf],           // 4: LEFT_LEG
    [cx - leftX * hipHalf, minY + 0.50 * height, cz - leftZ * hipHalf],           // 5: RIGHT_LEG
  ];
  const rootOrigin = [cx, Math.max(0.0, minY), cz];

  const armLatLo = 0.095 * height;
  const armLatHi = 0.165 * height;
  const headLatLo = 0.12 * height;
  const headLatHi = 0.22 * height;

  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    const x = positions[i3], y = positions[i3 + 1], z = positions[i3 + 2];
    const o = i * BODY_ZONE_COUNT;
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
      outWeights[o] = 1.0;
      outWeights[o + 1] = 0.0;
      outWeights[o + 2] = 0.0;
      outWeights[o + 3] = 0.0;
      outWeights[o + 4] = 0.0;
      outWeights[o + 5] = 0.0;
      continue;
    }

    const u = clamp((y - minY) / height, 0.0, 1.0);
    const lat = (x - cx) * leftX + (z - cz) * leftZ;
    const absLat = Math.abs(lat);

    const leftSide = smoothstepRange(-0.035, 0.035, lat);
    const rightSide = 1.0 - leftSide;

    const isArmLat = smoothstepRange(armLatLo, armLatHi, absLat);
    const isArmHeight = smoothstepRange(0.36, 0.48, u) * (1.0 - smoothstepRange(0.83, 0.90, u));
    const armBand = isArmLat * isArmHeight;

    const wHead = smoothstepRange(0.80, 0.88, u) * (1.0 - smoothstepRange(headLatLo, headLatHi, absLat));
    const wArmL = armBand * leftSide;
    const wArmR = armBand * rightSide;
    const legBand = (1.0 - smoothstepRange(0.46, 0.55, u)) * (1.0 - armBand);
    const wLegL = legBand * leftSide;
    const wLegR = legBand * rightSide;
    const wTorso = Math.max(0.0, 1.0 - (wHead + wArmL + wArmR + wLegL + wLegR));

    const sum = wTorso + wHead + wArmL + wArmR + wLegL + wLegR;
    const inv = sum > 1e-12 ? 1.0 / sum : 1.0;
    outWeights[o] = wTorso * inv;
    outWeights[o + 1] = wHead * inv;
    outWeights[o + 2] = wArmL * inv;
    outWeights[o + 3] = wArmR * inv;
    outWeights[o + 4] = wLegL * inv;
    outWeights[o + 5] = wLegR * inv;
  }

  return {
    weights: outWeights.subarray(0, n * BODY_ZONE_COUNT),
    pivots,
    rootOrigin,
    bounds: { minY, maxY, height, centroid },
    heading,
    usedSkeleton: false,
  };
}

// ---------------------------------------------------------------------------
// Counterfactual trajectory & pose evaluation (procedural + server branches)
// ---------------------------------------------------------------------------

function extractServerFrameRoot(frame) {
  if (!frame || typeof frame !== 'object') return null;
  if (v3IsFinite(frame.root)) return [frame.root[0], frame.root[1], frame.root[2]];
  if (v3IsFinite(frame.position)) return [frame.position[0], frame.position[1], frame.position[2]];
  if (v3IsFinite(frame.centroid)) return [frame.centroid[0], frame.centroid[1], frame.centroid[2]];
  const skel = extractCoco17Skeleton(frame.joints || frame.skeleton);
  if (skel) return skel.pelvis;
  const joints = unwrapSkeletonJoints(frame.joints || frame.skeleton);
  if (joints) {
    let sx = 0, sy = 0, sz = 0, c = 0;
    for (let id = 0; id < 17; id++) {
      const p = readJointPoint(joints, id);
      if (p) { sx += p[0]; sy += p[1]; sz += p[2]; c++; }
    }
    if (c > 0) return [sx / c, sy / c, sz / c];
  }
  return null;
}

function extractServerFrameYaw(frame, fallback) {
  if (frame && Number.isFinite(frame.yaw)) return frame.yaw;
  if (frame && Number.isFinite(frame.heading)) return frame.heading;
  const skel = extractCoco17Skeleton(frame && (frame.joints || frame.skeleton));
  if (skel && Number.isFinite(skel.heading)) return skel.heading;
  return fallback;
}

function limbSagittalPitch(top, bot, fwdX, fwdZ) {
  const dx = bot[0] - top[0];
  const dy = bot[1] - top[1];
  const dz = bot[2] - top[2];
  const fwdProj = dx * fwdX + dz * fwdZ;
  const downProj = Math.max(-dy, 0.05);
  return Math.atan2(fwdProj, downProj);
}

function wrapDeltaAngle(a) {
  let d = (a + Math.PI) % (Math.PI * 2);
  if (d < 0) d += Math.PI * 2;
  return d - Math.PI;
}

function evaluateServerTrajectory(branchSpec, t, lifetimeSec, heading) {
  const frames = branchSpec.frames || branchSpec.keyframes || branchSpec.trajectory || branchSpec.skeletons;
  const n = frames.length;
  const fps = Number.isFinite(branchSpec.fps) && branchSpec.fps > 0 ? branchSpec.fps : 20.0;
  const dtStep = Number.isFinite(branchSpec.dt) && branchSpec.dt > 0 ? branchSpec.dt : (1.0 / fps);

  const timeOf = (idx) => {
    const f = frames[idx];
    return f && Number.isFinite(f.t) ? f.t : idx * dtStep;
  };
  const t0 = timeOf(0);
  const tEnd = Math.max(t0 + 1e-4, timeOf(n - 1));
  const queryT = clamp(t0 + t, t0, tEnd);

  let i0 = 0;
  let i1 = 0;
  let alpha = 0.0;
  if (queryT >= tEnd) {
    i0 = n - 1;
    i1 = n - 1;
    alpha = 0.0;
  } else {
    for (let i = 0; i < n - 1; i++) {
      const ta = timeOf(i);
      const tb = timeOf(i + 1);
      if (queryT <= tb || i === n - 2) {
        i0 = i;
        i1 = i + 1;
        alpha = tb > ta + 1e-9 ? clamp((queryT - ta) / (tb - ta), 0.0, 1.0) : 0.0;
        break;
      }
    }
  }

  const fStart = frames[0];
  const fA = frames[i0];
  const fB = frames[i1];

  const rStart = extractServerFrameRoot(fStart) || [0, 0, 0];
  const rA = extractServerFrameRoot(fA) || rStart;
  const rB = extractServerFrameRoot(fB) || rA;
  const rNow = lerp3(rA, rB, alpha);

  const offset = [
    rNow[0] - rStart[0],
    Math.max(0.0, rNow[1] - rStart[1]),
    rNow[2] - rStart[2],
  ];

  const yaw0 = extractServerFrameYaw(fStart, heading);
  const yawA = extractServerFrameYaw(fA, yaw0);
  const yawB = extractServerFrameYaw(fB, yawA);
  const yawNow = yawA + wrapDeltaAngle(yawB - yawA) * alpha;
  const yawDelta = wrapDeltaAngle(yawNow - yaw0);

  const segDt = Math.max(1e-3, timeOf(i1) - timeOf(i0));
  const speed = i1 > i0 ? Math.hypot(rB[0] - rA[0], rB[2] - rA[2]) / segDt : 0.0;

  let headYaw = 0.0;
  let leftArmPitch = 0.0;
  let rightArmPitch = 0.0;
  let leftLegPitch = 0.0;
  let rightLegPitch = 0.0;
  let torsoPitch = 0.0;
  let torsoTwist = 0.0;
  let stridePhase = 0.0;

  const sk0 = extractCoco17Skeleton(fStart && (fStart.joints || fStart.skeleton));
  const skA = extractCoco17Skeleton(fA && (fA.joints || fA.skeleton));
  const skB = extractCoco17Skeleton(fB && (fB.joints || fB.skeleton));

  if (sk0 && skA && skB) {
    const f0x = Math.sin(yaw0), f0z = Math.cos(yaw0);
    const fnx = Math.sin(yawNow), fnz = Math.cos(yawNow);

    const la0 = limbSagittalPitch(sk0.lSh, sk0.lWri, f0x, f0z);
    const ra0 = limbSagittalPitch(sk0.rSh, sk0.rWri, f0x, f0z);
    const ll0 = limbSagittalPitch(sk0.lHip, sk0.lAnk, f0x, f0z);
    const rl0 = limbSagittalPitch(sk0.rHip, sk0.rAnk, f0x, f0z);

    const laA = limbSagittalPitch(skA.lSh, skA.lWri, fnx, fnz);
    const laB = limbSagittalPitch(skB.lSh, skB.lWri, fnx, fnz);
    const raA = limbSagittalPitch(skA.rSh, skA.rWri, fnx, fnz);
    const raB = limbSagittalPitch(skB.rSh, skB.rWri, fnx, fnz);
    const llA = limbSagittalPitch(skA.lHip, skA.lAnk, fnx, fnz);
    const llB = limbSagittalPitch(skB.lHip, skB.lAnk, fnx, fnz);
    const rlA = limbSagittalPitch(skA.rHip, skA.rAnk, fnx, fnz);
    const rlB = limbSagittalPitch(skB.rHip, skB.rAnk, fnx, fnz);

    leftArmPitch = clamp((laA + (laB - laA) * alpha) - la0, -1.1, 1.1);
    rightArmPitch = clamp((raA + (raB - raA) * alpha) - ra0, -1.1, 1.1);
    leftLegPitch = clamp((llA + (llB - llA) * alpha) - ll0, -1.0, 1.0);
    rightLegPitch = clamp((rlA + (rlB - rlA) * alpha) - rl0, -1.0, 1.0);
    torsoPitch = clamp(speed * 0.06 * smooth01(t / 0.35), 0.0, 0.14);
  } else {
    // Derive stride kinematics smoothly from root speed when only root+yaw keyframes exist.
    const gaitEnv = smooth01(t / 0.45) * clamp(speed / 0.6, 0.0, 1.25);
    stridePhase = 5.4 * smoothRampIntegral(t, 0.40);
    leftLegPitch = 0.40 * gaitEnv * Math.sin(stridePhase);
    rightLegPitch = -0.40 * gaitEnv * Math.sin(stridePhase);
    leftArmPitch = -0.34 * gaitEnv * Math.sin(stridePhase);
    rightArmPitch = 0.34 * gaitEnv * Math.sin(stridePhase);
    torsoPitch = 0.05 * gaitEnv;
    torsoTwist = 0.08 * gaitEnv * Math.sin(stridePhase);
  }

  const fadeIn = 0.58 + 0.42 * smooth01(t / 0.30);
  const fadeOut = 1.0 - smoothstepRange(Math.max(0.1, lifetimeSec - 0.85), lifetimeSec, t);
  const dissolve = smoothstepRange(lifetimeSec * 0.35, lifetimeSec * 0.96, t);

  return {
    t,
    offset,
    yawDelta,
    headYaw,
    headPitch: 0.0,
    torsoPitch,
    torsoTwist,
    leftArmPitch,
    rightArmPitch,
    leftLegPitch,
    rightLegPitch,
    opacity: clamp(fadeIn * fadeOut, 0.0, 1.0),
    dissolve,
    stridePhase,
    speed,
  };
}

/**
 * Evaluate a counterfactual branch pose at time tSec >= 0.
 * Guarantees exact C0 continuity (offset === [0,0,0], all angles === 0 at t=0)
 * and C1 velocity continuity (d/dt offset|_{t=0} === initialVelocity).
 * Accepts either a built-in style string ('diverge_left' | 'diverge_right' |
 * 'pause_look_back' | 'walk_past') or a branch object (including server motion_branch).
 */
export function evaluateBranchPose(branchSpec, tSec, opts = {}) {
  const t = Number.isFinite(tSec) && tSec > 0.0 ? tSec : 0.0;
  const specObj = (branchSpec && typeof branchSpec === 'object') ? branchSpec : null;
  const styleRaw = typeof branchSpec === 'string'
    ? branchSpec
    : (specObj && typeof specObj.style === 'string' ? specObj.style : 'diverge_left');
  const style = styleRaw.trim().toLowerCase();

  const heading = Number.isFinite(opts.heading)
    ? opts.heading
    : (specObj && Number.isFinite(specObj.heading) ? specObj.heading : 0.0);
  const lifetimeSec = Number.isFinite(opts.lifetimeSec) && opts.lifetimeSec > 0.2
    ? opts.lifetimeSec
    : (specObj && Number.isFinite(specObj.lifetimeSec) && specObj.lifetimeSec > 0.2
      ? specObj.lifetimeSec
      : (specObj && Number.isFinite(specObj.horizon_s) && specObj.horizon_s > 0.2
        ? specObj.horizon_s
        : 5.0));

  // Use server-supplied trajectory keyframes when present.
  const serverFrames = specObj && (specObj.frames || specObj.keyframes || specObj.trajectory || specObj.skeletons);
  if (Array.isArray(serverFrames) && serverFrames.length >= 2) {
    return evaluateServerTrajectory(specObj, t, lifetimeSec, heading);
  }

  const v0 = opts.initialVelocity || (specObj && (specObj.initialVelocity || specObj.velocity)) || null;
  const vx0 = v0 && Number.isFinite(v0[0]) ? v0[0] : 0.0;
  const vz0 = v0 && Number.isFinite(v0[2]) ? v0[2] : 0.0;

  const fwdX = Math.sin(heading);
  const fwdZ = Math.cos(heading);
  const leftX = Math.cos(heading);
  const leftZ = -Math.sin(heading);

  // Smooth C1 coast from initial horizontal velocity: 0 at t=0, derivative = v0 at t=0.
  const tauCoast = 0.55;
  const coastK = tauCoast * (1.0 - Math.exp(-t / tauCoast));
  const coastX = vx0 * coastK;
  const coastZ = vz0 * coastK;

  let dx = coastX;
  let dy = 0.0;
  let dz = coastZ;
  let yawDelta = 0.0;
  let headYaw = 0.0;
  let headPitch = 0.0;
  let torsoPitch = 0.0;
  let torsoTwist = 0.0;
  let leftArmPitch = 0.0;
  let rightArmPitch = 0.0;
  let leftLegPitch = 0.0;
  let rightLegPitch = 0.0;
  let stridePhase = 0.0;
  let speed = Math.hypot(vx0, vz0) * Math.exp(-t / tauCoast);

  if (style === 'diverge_left' || style === 'diverge_right') {
    const side = style === 'diverge_left' ? 1.0 : -1.0;
    const tau = 0.65;
    const turnEase = smooth01(t / 2.2);
    yawDelta = side * 0.62 * turnEase;
    const distFwd = 0.82 * smoothRampIntegral(t, tau) * Math.cos(0.35 * Math.abs(yawDelta));
    const distLat = side * 0.52 * smoothRampIntegral(t, 1.15);
    dx = coastX + fwdX * distFwd + leftX * distLat;
    dz = coastZ + fwdZ * distFwd + leftZ * distLat;

    const gaitEnv = smooth01(t / 0.55);
    stridePhase = 5.4 * smoothRampIntegral(t, 0.45);
    const sPhase = Math.sin(stridePhase);
    leftLegPitch = 0.44 * gaitEnv * sPhase;
    rightLegPitch = -0.44 * gaitEnv * sPhase;
    leftArmPitch = -0.38 * gaitEnv * sPhase;
    rightArmPitch = 0.38 * gaitEnv * sPhase;
    dy = 0.020 * gaitEnv * 0.5 * (1.0 - Math.cos(2.0 * stridePhase));
    headYaw = side * 0.24 * smooth01(t / 1.4);
    torsoPitch = 0.055 * gaitEnv;
    torsoTwist = 0.08 * gaitEnv * sPhase;
    speed = 0.82 * (1.0 - Math.exp(-t / tau));
  } else if (style === 'pause_look_back') {
    const stepFwd = 0.32 * smooth01(t / 1.35);
    const stepLat = 0.14 * smooth01(t / 1.60);
    dx = coastX + fwdX * stepFwd + leftX * stepLat;
    dz = coastZ + fwdZ * stepFwd + leftZ * stepLat;

    const stepEnv = smooth01(t / 0.35) * (1.0 - smoothstepRange(1.1, 1.85, t));
    stridePhase = 4.6 * smoothRampIntegral(Math.min(t, 1.85), 0.35);
    const sPhase = Math.sin(stridePhase);
    leftLegPitch = 0.28 * stepEnv * sPhase;
    rightLegPitch = -0.28 * stepEnv * sPhase;
    leftArmPitch = -0.22 * stepEnv * sPhase;
    rightArmPitch = 0.22 * stepEnv * sPhase;
    dy = 0.012 * stepEnv * 0.5 * (1.0 - Math.cos(2.0 * stridePhase));

    const lookEnv = smoothstepRange(0.55, 1.75, t);
    yawDelta = -0.34 * lookEnv;
    headYaw = -0.78 * lookEnv;
    headPitch = 0.04 * lookEnv;
    torsoTwist = -0.22 * lookEnv;
    torsoPitch = 0.02 * stepEnv;
    speed = 0.32 * stepEnv;
  } else {
    // 'walk_past' (and default fallback for any unknown procedural name)
    const tau = 0.58;
    const distFwd = 1.02 * smoothRampIntegral(t, tau);
    const distLat = -0.18 * smooth01(t / 1.8);
    dx = coastX + fwdX * distFwd + leftX * distLat;
    dz = coastZ + fwdZ * distFwd + leftZ * distLat;
    yawDelta = -0.08 * smooth01(t / 1.8);

    const gaitEnv = smooth01(t / 0.48);
    stridePhase = 6.0 * smoothRampIntegral(t, 0.40);
    const sPhase = Math.sin(stridePhase);
    leftLegPitch = 0.50 * gaitEnv * sPhase;
    rightLegPitch = -0.50 * gaitEnv * sPhase;
    leftArmPitch = -0.44 * gaitEnv * sPhase;
    rightArmPitch = 0.44 * gaitEnv * sPhase;
    dy = 0.024 * gaitEnv * 0.5 * (1.0 - Math.cos(2.0 * stridePhase));
    headYaw = 0.10 * smooth01(t / 1.5);
    torsoPitch = 0.07 * gaitEnv;
    torsoTwist = 0.10 * gaitEnv * sPhase;
    speed = 1.02 * (1.0 - Math.exp(-t / tau));
  }

  const fadeIn = 0.58 + 0.42 * smooth01(t / 0.30);
  const fadeOut = 1.0 - smoothstepRange(Math.max(0.1, lifetimeSec - 0.85), lifetimeSec, t);
  const dissolve = smoothstepRange(lifetimeSec * 0.35, lifetimeSec * 0.96, t);

  return {
    t,
    offset: [dx, dy, dz],
    yawDelta,
    headYaw,
    headPitch,
    torsoPitch,
    torsoTwist,
    leftArmPitch,
    rightArmPitch,
    leftLegPitch,
    rightLegPitch,
    opacity: clamp(fadeIn * fadeOut, 0.0, 1.0),
    dissolve,
    stridePhase,
    speed,
  };
}

// Zero-allocation composition of one rigid 4x4 column-major zone skinning matrix:
// M = T(rootOrigin + rootOffset) * R_y(yawDelta) * T(pivot - rootOrigin)
//     * R_y(localYaw) * R_rightAxis(localPitch) * T(-pivot)
function writeZoneMatrix(
  out,
  off,
  rootOrigin,
  rootOffset,
  yawDelta,
  pivot,
  rightX,
  rightZ,
  localPitch,
  localYaw
) {
  // 1. Local pitch around horizontal unit vector u = (rightX, 0, rightZ) via Rodrigues.
  const cp = Math.cos(localPitch);
  const sp = Math.sin(localPitch);
  const omc = 1.0 - cp;
  const p00 = cp + rightX * rightX * omc;
  const p01 = -rightZ * sp;
  const p02 = rightX * rightZ * omc;
  const p10 = rightZ * sp;
  const p11 = cp;
  const p12 = -rightX * sp;
  const p20 = rightX * rightZ * omc;
  const p21 = rightX * sp;
  const p22 = cp + rightZ * rightZ * omc;

  // 2. Combined yaw (yawDelta + localYaw) around +Y left-multiplied onto R_pitch.
  const totalYaw = yawDelta + localYaw;
  const cy = Math.cos(totalYaw);
  const sy = Math.sin(totalYaw);
  // R_y(a) = [ cy, 0, sy; 0, 1, 0; -sy, 0, cy ]
  const r00 = cy * p00 + sy * p20;
  const r01 = cy * p01 + sy * p21;
  const r02 = cy * p02 + sy * p22;
  const r10 = p10;
  const r11 = p11;
  const r12 = p12;
  const r20 = -sy * p00 + cy * p20;
  const r21 = -sy * p01 + cy * p21;
  const r22 = -sy * p02 + cy * p22;

  // 3. Pivot position after root yaw + root translation.
  const cr = Math.cos(yawDelta);
  const sr = Math.sin(yawDelta);
  const dpx = pivot[0] - rootOrigin[0];
  const dpy = pivot[1] - rootOrigin[1];
  const dpz = pivot[2] - rootOrigin[2];

  const worldPivotX = rootOrigin[0] + rootOffset[0] + (cr * dpx + sr * dpz);
  const worldPivotY = rootOrigin[1] + rootOffset[1] + dpy;
  const worldPivotZ = rootOrigin[2] + rootOffset[2] + (-sr * dpx + cr * dpz);

  // 4. Final translation: worldPivot - R_total * pivot.
  const px = pivot[0], py = pivot[1], pz = pivot[2];
  const tx = worldPivotX - (r00 * px + r01 * py + r02 * pz);
  const ty = worldPivotY - (r10 * px + r11 * py + r12 * pz);
  const tz = worldPivotZ - (r20 * px + r21 * py + r22 * pz);

  // Column-major 4x4 storage.
  out[off + 0] = r00;  out[off + 1] = r10;  out[off + 2] = r20;  out[off + 3] = 0.0;
  out[off + 4] = r01;  out[off + 5] = r11;  out[off + 6] = r21;  out[off + 7] = 0.0;
  out[off + 8] = r02;  out[off + 9] = r12;  out[off + 10] = r22; out[off + 11] = 0.0;
  out[off + 12] = tx;  out[off + 13] = ty;  out[off + 14] = tz;  out[off + 15] = 1.0;
}

/**
 * Build the 6 column-major 4x4 zone skinning matrices into a Float32Array(96).
 * Matches PARALLEL_CLONE_VS linear blend skinning identically.
 */
export function buildZoneMatrices(pose, pivots, rootOrigin, heading = 0.0, outMats = null) {
  const mats = outMats && outMats.length >= BODY_ZONE_COUNT * 16
    ? outMats
    : new Float32Array(BODY_ZONE_COUNT * 16);

  const rightX = -Math.cos(heading);
  const rightZ = Math.sin(heading);
  const offset = pose.offset || [0, 0, 0];
  const yawDelta = pose.yawDelta || 0.0;

  // 0: TORSO (slight forward lean via -torsoPitch, subtle counter-twist)
  writeZoneMatrix(
    mats, 0, rootOrigin, offset, yawDelta, pivots[0],
    rightX, rightZ, -(pose.torsoPitch || 0.0), pose.torsoTwist || 0.0
  );
  // 1: HEAD
  writeZoneMatrix(
    mats, 16, rootOrigin, offset, yawDelta, pivots[1],
    rightX, rightZ, -(pose.headPitch || 0.0), (pose.torsoTwist || 0.0) * 0.4 + (pose.headYaw || 0.0)
  );
  // 2: LEFT_ARM
  writeZoneMatrix(
    mats, 32, rootOrigin, offset, yawDelta, pivots[2],
    rightX, rightZ, pose.leftArmPitch || 0.0, (pose.torsoTwist || 0.0) * 0.6
  );
  // 3: RIGHT_ARM
  writeZoneMatrix(
    mats, 48, rootOrigin, offset, yawDelta, pivots[3],
    rightX, rightZ, pose.rightArmPitch || 0.0, (pose.torsoTwist || 0.0) * 0.6
  );
  // 4: LEFT_LEG
  writeZoneMatrix(
    mats, 64, rootOrigin, offset, yawDelta, pivots[4],
    rightX, rightZ, pose.leftLegPitch || 0.0, 0.0
  );
  // 5: RIGHT_LEG
  writeZoneMatrix(
    mats, 80, rootOrigin, offset, yawDelta, pivots[5],
    rightX, rightZ, pose.rightLegPitch || 0.0, 0.0
  );

  return mats;
}

/**
 * Pure CPU 6-zone linear blend skinning (exact parity with PARALLEL_CLONE_VS).
 * Transforms `count` rest-pose vertices using per-vertex 6-zone weights and 6 mat4s.
 */
export function skinVertices(restPositions, weights, zoneMats, count, outPositions = null) {
  const n = Math.max(0, count | 0);
  const dst = outPositions && outPositions.length >= n * 3
    ? outPositions
    : new Float32Array(n * 3);

  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    const wOff = i * BODY_ZONE_COUNT;
    const x = restPositions[i3];
    const y = restPositions[i3 + 1];
    const z = restPositions[i3 + 2];

    let sx = 0.0;
    let sy = 0.0;
    let sz = 0.0;

    for (let k = 0; k < BODY_ZONE_COUNT; k++) {
      const w = weights[wOff + k];
      if (w === 0.0) continue;
      const m = k * 16;
      sx += w * (zoneMats[m + 0] * x + zoneMats[m + 4] * y + zoneMats[m + 8] * z + zoneMats[m + 12]);
      sy += w * (zoneMats[m + 1] * x + zoneMats[m + 5] * y + zoneMats[m + 9] * z + zoneMats[m + 13]);
      sz += w * (zoneMats[m + 2] * x + zoneMats[m + 6] * y + zoneMats[m + 10] * z + zoneMats[m + 14]);
    }

    dst[i3] = sx;
    dst[i3 + 1] = sy;
    dst[i3 + 2] = sz;
  }

  return dst.subarray(0, n * 3);
}

// ---------------------------------------------------------------------------
// ParallelPathLayer WebGL2 renderer
// ---------------------------------------------------------------------------

function normalizeBlendStyle(style) {
  if (typeof style !== 'string') return null;
  const key = style.trim().toLowerCase();
  return Object.prototype.hasOwnProperty.call(CLONE_BLEND_STYLES, key) ? key : null;
}

export class ParallelPathLayer {
  /** @param {WebGL2RenderingContext|null} gl */
  constructor(gl, opts = {}) {
    this.gl = gl || null;
    this._disposed = false;
    this._maxPoints = Number.isFinite(opts.maxPoints) && opts.maxPoints > 0
      ? Math.min(opts.maxPoints | 0, 65536)
      : MAX_CLONE_POINTS;
    this._maxClones = Number.isFinite(opts.maxClones) && opts.maxClones > 0
      ? Math.min(opts.maxClones | 0, MAX_CLONES)
      : MAX_CLONES;
    this._defaultLifetimeSec = Number.isFinite(opts.lifetimeSec) && opts.lifetimeSec > 0.2
      ? opts.lifetimeSec
      : 5.0;
    this._loop = opts.loop !== undefined ? Boolean(opts.loop) : true;
    this._blendStyle = normalizeBlendStyle(opts.blendStyle || opts.blendMode) || 'hologram';

    // Snapshot state (shared by all active clones from the current fork).
    this._pointCount = 0;
    this._hasRgb = false;
    this._pivots = null;
    this._rootOrigin = [0, 0, 0];
    this._heading = 0.0;
    this._usedSkeleton = false;
    this._forkSeq = 0;

    // Pre-allocated CPU scratch buffers for fork snapshots (reused across forks).
    this._posScratch = new Float32Array(this._maxPoints * 3);
    this._rgbScratch = new Uint8Array(this._maxPoints * 3);
    this._weightsScratch = new Float32Array(this._maxPoints * BODY_ZONE_COUNT);
    this._weightsAScratch = new Float32Array(this._maxPoints * 4);
    this._weightsBScratch = new Float32Array(this._maxPoints * 2);

    // Pre-allocated clone slots (up to MAX_CLONES = 3).
    this._clones = [];
    for (let i = 0; i < this._maxClones; i++) {
      this._clones.push({
        slot: i,
        active: false,
        id: `clone_${i}`,
        spec: DEFAULT_FORK_STYLES[i % DEFAULT_FORK_STYLES.length],
        styleName: DEFAULT_FORK_STYLES[i % DEFAULT_FORK_STYLES.length],
        ageSec: 0.0,
        lifetimeSec: this._defaultLifetimeSec,
        loop: this._loop,
        tint: CLONE_TINTS_LINEAR[i % CLONE_TINTS_LINEAR.length],
        seed: (i + 1) * 1.37,
        pose: null,
        zoneMats: new Float32Array(BODY_ZONE_COUNT * 16),
      });
    }
    this._activeCount = 0;

    // GPU resources (pre-allocated once, zero per-frame buffer churn).
    this._prog = null;
    this._vao = null;
    this._bufPos = null;
    this._bufRgb = null;
    this._bufWeightsA = null;
    this._bufWeightsB = null;
    this._maxPointSize = 64.0;

    if (this.gl) {
      this._initGl();
    }
  }

  _initGl() {
    const gl = this.gl;
    const ptRange = gl.getParameter(gl.ALIASED_POINT_SIZE_RANGE);
    if (ptRange && Number.isFinite(ptRange[1]) && ptRange[1] > 0) {
      this._maxPointSize = ptRange[1];
    }

    this._prog = createProgram(gl, 'parallel_clone', PARALLEL_CLONE_VS, PARALLEL_CLONE_FS);
    this._bufPos = createDynamicBuffer(gl, gl.ARRAY_BUFFER);
    this._bufRgb = createDynamicBuffer(gl, gl.ARRAY_BUFFER);
    this._bufWeightsA = createDynamicBuffer(gl, gl.ARRAY_BUFFER);
    this._bufWeightsB = createDynamicBuffer(gl, gl.ARRAY_BUFFER);

    this._vao = gl.createVertexArray();
    gl.bindVertexArray(this._vao);

    gl.bindBuffer(gl.ARRAY_BUFFER, this._bufPos.buf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this._bufRgb.buf);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.UNSIGNED_BYTE, true, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this._bufWeightsA.buf);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this._bufWeightsB.buf);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 2, gl.FLOAT, false, 0, 0);

    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }

  /**
   * Snapshot the live subject cloud and spawn 1..3 parallel clones peeling off at t=0.
   * opts: { positions, rgb, count, centroid, heading, velocity, skeleton,
   *         branches, styles, cloneCount, lifetimeSec, loop, blendMode, blendStyle }
   */
  forkFromCapture(opts = {}) {
    if (this._disposed) return 0;
    const positions = opts.positions;
    const srcCount = Math.max(0, (opts.count ?? (positions ? (positions.length / 3) | 0 : 0)) | 0);
    if (!positions || srcCount <= 0) {
      return 0;
    }

    const sub = subsamplePointCloud(
      positions,
      opts.rgb || null,
      srcCount,
      this._maxPoints,
      this._posScratch,
      this._rgbScratch
    );
    if (sub.count <= 0) {
      return 0;
    }

    const skin = computeBodyZoneWeights(sub.positions, sub.count, {
      skeleton: opts.skeleton || null,
      centroid: opts.centroid || null,
      heading: opts.heading,
      outWeights: this._weightsScratch,
    });

    this._pointCount = sub.count;
    this._hasRgb = sub.hasRgb;
    this._pivots = skin.pivots;
    this._rootOrigin = skin.rootOrigin;
    this._heading = skin.heading;
    this._usedSkeleton = skin.usedSkeleton;
    this._forkSeq++;

    if (opts.blendStyle || opts.blendMode) {
      this.setBlendStyle(opts.blendStyle || opts.blendMode);
    }

    // Pack 6-zone weights into vec4 (A) + vec2 (B) for vertex shader attributes.
    const wSrc = skin.weights;
    const wA = this._weightsAScratch;
    const wB = this._weightsBScratch;
    for (let i = 0; i < sub.count; i++) {
      const s6 = i * BODY_ZONE_COUNT;
      const a4 = i * 4;
      const b2 = i * 2;
      wA[a4] = wSrc[s6];
      wA[a4 + 1] = wSrc[s6 + 1];
      wA[a4 + 2] = wSrc[s6 + 2];
      wA[a4 + 3] = wSrc[s6 + 3];
      wB[b2] = wSrc[s6 + 4];
      wB[b2 + 1] = wSrc[s6 + 5];
    }

    // Upload snapshot once at fork time (never touched again during update/render).
    if (this.gl && this._vao) {
      const gl = this.gl;
      gl.bindVertexArray(this._vao);
      uploadDynamicBuffer(gl, this._bufPos, sub.positions, gl.STATIC_DRAW);
      if (sub.hasRgb && sub.rgb) {
        gl.enableVertexAttribArray(1);
        uploadDynamicBuffer(gl, this._bufRgb, sub.rgb, gl.STATIC_DRAW);
      } else {
        gl.disableVertexAttribArray(1);
      }
      uploadDynamicBuffer(gl, this._bufWeightsA, wA.subarray(0, sub.count * 4), gl.STATIC_DRAW);
      uploadDynamicBuffer(gl, this._bufWeightsB, wB.subarray(0, sub.count * 2), gl.STATIC_DRAW);
      gl.bindVertexArray(null);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
    }

    // Build branch specs (1..3 clones) from server branches or procedural styles.
    const specs = [];
    if (Array.isArray(opts.branches) && opts.branches.length > 0) {
      const nB = Math.min(this._maxClones, opts.branches.length);
      for (let i = 0; i < nB; i++) {
        specs.push(opts.branches[i]);
      }
    } else if (Array.isArray(opts.styles) && opts.styles.length > 0) {
      const nS = Math.min(this._maxClones, opts.styles.length);
      for (let i = 0; i < nS; i++) {
        specs.push(opts.styles[i]);
      }
    } else {
      const requested = Number.isFinite(opts.cloneCount)
        ? clamp(opts.cloneCount | 0, 1, this._maxClones)
        : Math.min(2, this._maxClones);
      for (let i = 0; i < requested; i++) {
        specs.push(DEFAULT_FORK_STYLES[i % DEFAULT_FORK_STYLES.length]);
      }
    }

    const life = Number.isFinite(opts.lifetimeSec) && opts.lifetimeSec > 0.2
      ? opts.lifetimeSec
      : this._defaultLifetimeSec;
    const loop = opts.loop !== undefined ? Boolean(opts.loop) : this._loop;
    const initialVelocity = v3IsFinite(opts.velocity) ? [opts.velocity[0], 0.0, opts.velocity[2]] : null;

    let active = 0;
    for (let i = 0; i < this._maxClones; i++) {
      const c = this._clones[i];
      if (i < specs.length) {
        const spec = specs[i];
        c.active = true;
        c.id = (spec && typeof spec === 'object' && spec.id) ? String(spec.id) : `clone_${this._forkSeq}_${i}`;
        c.spec = spec;
        c.styleName = typeof spec === 'string'
          ? spec
          : (spec && typeof spec.style === 'string' ? spec.style : DEFAULT_FORK_STYLES[i % DEFAULT_FORK_STYLES.length]);
        c.ageSec = 0.0;
        c.lifetimeSec = (spec && typeof spec === 'object' && Number.isFinite(spec.lifetimeSec) && spec.lifetimeSec > 0.2)
          ? spec.lifetimeSec
          : (spec && typeof spec === 'object' && Number.isFinite(spec.horizon_s) && spec.horizon_s > 0.2
            ? spec.horizon_s
            : life);
        c.loop = loop;
        c.initialVelocity = initialVelocity;
        c.seed = (i + 1) * 1.37 + (this._forkSeq % 17) * 0.19;
        // Evaluate exact t=0 pose (zoneMats === Identity for C0 continuity).
        c.pose = evaluateBranchPose(c.spec, 0.0, {
          heading: this._heading,
          lifetimeSec: c.lifetimeSec,
          initialVelocity: c.initialVelocity,
        });
        buildZoneMatrices(c.pose, this._pivots, this._rootOrigin, this._heading, c.zoneMats);
        active++;
      } else {
        c.active = false;
        c.pose = null;
      }
    }
    this._activeCount = active;
    return active;
  }

  /** Advance active clones by dtSec (zero GL uploads, zero allocations). */
  update(dtSec) {
    if (this._disposed || this._activeCount === 0 || !this._pivots) return 0;
    const dt = Number.isFinite(dtSec) ? clamp(dtSec, 0.0, 0.25) : 0.0;

    let active = 0;
    for (let i = 0; i < this._maxClones; i++) {
      const c = this._clones[i];
      if (!c.active) continue;

      c.ageSec += dt;
      if (c.ageSec >= c.lifetimeSec) {
        if (c.loop) {
          c.ageSec = c.ageSec % c.lifetimeSec;
        } else {
          c.active = false;
          c.pose = null;
          continue;
        }
      }

      c.pose = evaluateBranchPose(c.spec, c.ageSec, {
        heading: this._heading,
        lifetimeSec: c.lifetimeSec,
        initialVelocity: c.initialVelocity,
      });
      buildZoneMatrices(c.pose, this._pivots, this._rootOrigin, this._heading, c.zoneMats);
      active++;
    }
    this._activeCount = active;
    return active;
  }

  /**
   * Render all active clones. Restores default GL draw state cleanly.
   * Accepts (viewProjMat4, state) or (engineCtx, state).
   */
  render(viewProj, state = {}) {
    if (this._disposed || !this.gl || !this._prog || !this._vao) return;
    if (this._activeCount <= 0 || this._pointCount <= 0) return;

    let vp = viewProj;
    let st = state || {};
    if (viewProj && !(viewProj instanceof Float32Array) && !Array.isArray(viewProj) && viewProj.viewProj) {
      vp = viewProj.viewProj;
      st = { ...viewProj, ...st };
    }
    if (!vp) return;

    const gl = this.gl;
    const u = this._prog.u;
    const styleName = normalizeBlendStyle(st.blendStyle || st.blendMode) || this._blendStyle;
    const styleId = CLONE_BLEND_STYLES[styleName] ?? 1;
    const camPos = st.camPos || [0, 1.6, 3.0];
    const projScale = Number.isFinite(st.projScale) && st.projScale > 0 ? st.projScale : 600.0;
    const dpr = Math.max(Number.isFinite(st.dpr) ? st.dpr : 1.0, 0.5);
    const pointSize = Number.isFinite(st.pointSize) ? st.pointSize : 1.0;
    const timeSec = Number.isFinite(st.time) ? st.time : 0.0;
    const opacityScale = Number.isFinite(st.opacity) ? clamp(st.opacity, 0.0, 1.0) : 1.0;

    try {
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.depthMask(false);
      gl.enable(gl.BLEND);
      if (styleId === 1) {
        gl.blendFunc(gl.ONE, gl.ONE);
      } else {
        gl.blendFuncSeparate(
          gl.SRC_ALPHA,
          gl.ONE_MINUS_SRC_ALPHA,
          gl.ONE,
          gl.ONE_MINUS_SRC_ALPHA
        );
      }

      gl.useProgram(this._prog.prog);
      if (u.uViewProj != null) gl.uniformMatrix4fv(u.uViewProj, false, vp);
      if (u.uCamPos != null) gl.uniform3f(u.uCamPos, camPos[0], camPos[1], camPos[2]);
      if (u.uBlendStyle != null) gl.uniform1i(u.uBlendStyle, styleId);
      if (u.uTime != null) gl.uniform1f(u.uTime, timeSec);
      if (u.uPointSize != null) gl.uniform1f(u.uPointSize, pointSize);
      if (u.uProjScale != null) gl.uniform1f(u.uProjScale, projScale);
      if (u.uDpr != null) gl.uniform1f(u.uDpr, dpr);
      if (u.uMaxPointSize != null) gl.uniform1f(u.uMaxPointSize, this._maxPointSize);
      if (u.uHasRgb != null) gl.uniform1f(u.uHasRgb, this._hasRgb ? 1.0 : 0.0);

      bindLightingUniforms(gl, u, st.lighting || DEFAULT_LIGHTING);
      bindDirectOutputUniforms(gl, u, Boolean(st.directOutput), st.exposure ?? 1.0);

      gl.bindVertexArray(this._vao);
      if (!this._hasRgb) {
        gl.vertexAttrib3f(1, 1.0, 1.0, 1.0);
      }

      for (let i = 0; i < this._maxClones; i++) {
        const c = this._clones[i];
        if (!c.active || !c.pose) continue;
        const op = c.pose.opacity * opacityScale;
        if (op <= 0.002) continue;

        if (u.uZoneMats != null) gl.uniformMatrix4fv(u.uZoneMats, false, c.zoneMats);
        if (u.uCloneTint != null) gl.uniform3f(u.uCloneTint, c.tint[0], c.tint[1], c.tint[2]);
        if (u.uOpacity != null) gl.uniform1f(u.uOpacity, op);
        if (u.uDissolve != null) gl.uniform1f(u.uDissolve, c.pose.dissolve);
        if (u.uAgeSec != null) gl.uniform1f(u.uAgeSec, c.ageSec);
        if (u.uCloneSeed != null) gl.uniform1f(u.uCloneSeed, c.seed);

        gl.drawArrays(gl.POINTS, 0, this._pointCount);
      }
    } finally {
      restoreDefaultDrawState(gl);
    }
  }

  clear() {
    for (let i = 0; i < this._maxClones; i++) {
      this._clones[i].active = false;
      this._clones[i].pose = null;
      this._clones[i].ageSec = 0.0;
    }
    this._activeCount = 0;
    this._pointCount = 0;
  }

  getActiveCount() {
    return this._activeCount;
  }

  getPointCount() {
    return this._pointCount;
  }

  setBlendStyle(style) {
    const next = normalizeBlendStyle(style);
    if (!next) return false;
    this._blendStyle = next;
    return true;
  }

  getBlendStyle() {
    return this._blendStyle;
  }

  setLoop(enabled) {
    this._loop = Boolean(enabled);
    for (let i = 0; i < this._maxClones; i++) {
      this._clones[i].loop = this._loop;
    }
  }

  setLifetime(sec) {
    if (!Number.isFinite(sec) || sec <= 0.2) return;
    this._defaultLifetimeSec = sec;
    for (let i = 0; i < this._maxClones; i++) {
      if (this._clones[i].active) {
        this._clones[i].lifetimeSec = sec;
      }
    }
  }

  /** Return lightweight status descriptors for active clones. */
  getClones() {
    const out = [];
    for (let i = 0; i < this._maxClones; i++) {
      const c = this._clones[i];
      if (!c.active) continue;
      out.push({
        id: c.id,
        slot: c.slot,
        style: c.styleName,
        ageSec: c.ageSec,
        lifetimeSec: c.lifetimeSec,
        opacity: c.pose ? c.pose.opacity : 0.0,
        offset: c.pose ? [c.pose.offset[0], c.pose.offset[1], c.pose.offset[2]] : [0, 0, 0],
        yawDelta: c.pose ? c.pose.yawDelta : 0.0,
      });
    }
    return out;
  }

  dispose() {
    if (this._disposed) return;
    this.clear();
    if (this.gl) {
      const gl = this.gl;
      if (this._vao) { gl.deleteVertexArray(this._vao); this._vao = null; }
      deleteDynamicBuffer(gl, this._bufPos);
      deleteDynamicBuffer(gl, this._bufRgb);
      deleteDynamicBuffer(gl, this._bufWeightsA);
      deleteDynamicBuffer(gl, this._bufWeightsB);
      if (this._prog && this._prog.prog) {
        gl.deleteProgram(this._prog.prog);
        this._prog = null;
      }
    }
    this._disposed = true;
  }
}
