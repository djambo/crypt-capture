// GPU depth-texture pipeline for CPV4 (and dense depth-grid) streams.
//
// Per-sensor GPU state (`DepthGpuState`):
// - Single `R16UI` depth texture updated in-place via `texSubImage2D` (zero realloc).
// - Double-buffered 64px-bucketed `RGBA8` cropped-color textures updated via
//   `texSubImage2D` (from Worker-decoded `ImageBitmap` or raw RGB scatter).
// - Lightweight ping-pong GPU filter FBO (`RGBA16F` / `RGBA32F`) running ONCE per
//   incoming 30 Hz sensor frame (0 FBO passes on interpolated 60/90/120 Hz frames
//   and 0 per-eye FBO duplication in WebXR!):
//     Pass 1 (`DEPTH_FILTER_FS`): flying-pixel rejection + 3x3 joint-bilateral
//       spatial smoothing + GPU One-Euro temporal depth denoise.
//     Pass 2 (`DEPTH_NORMAL_FS`): smooth optical-space normals + silhouette border.
// - Depth-discontinuity-aware temporal interpolation `(prev, curr, alpha)` paced
//   to the stream's cadence directly inside `GPU_POINTS_VS`, `GPU_MESH_VS`, and
//   `GPU_SPLAT_VS` (lerps `z`, normal, and color where `|zB - zA| < snapThresh`,
//   snaps cleanly at silhouettes/disocclusions).
// - Zero-upload procedural GPU Mesh (`drawArrays(TRIANGLES, 0, quads * 6)` over
//   the tight `activeRect`, 0 bytes/frame dynamic IBO upload and 100% SIMD wave
//   occupancy on Adreno/Quest 3 & SwiftShader), GPU 4-neighbor surfel sizing for
//   Splats, and GPU MRT home-texture scatter for `ParticleField` (0 CPU
//   `sampleWorldPoints` alloc).
//
// Strictly zero protocol-layer imports and zero `gl.getParameter`/
// `gl.isEnabled` readbacks in draw paths.

import {
  HEADER,
  COMMON_MATH,
  LIGHTING_GLSL,
  DIRECT_OUT_GLSL,
  COLOR_MODE_GLSL,
  UNPROJECT_UNIFORMS,
  FULLSCREEN_VS,
  COLOR_MODE_MAP,
  MAX_SHADER_SENSORS,
  bindLightingUniforms,
  bindDirectOutputUniforms,
} from '../shader_common.js';
import {
  createDataTexture,
  createFullscreenVao,
  detectFloatRenderFormat,
  restoreDefaultDrawState,
} from '../gl_utils.js';
import {
  IDENTITY_M4,
  DEFAULT_RENDER_OPTIONS,
  getCachedProgram,
  bindUnprojectUniforms,
  resolveSensorColorLin,
  computeWavePhase,
  computeInvViewRot,
  getMaxPointSize,
  getDepthRampRange,
} from './frame_geom.js';

const PROG_FILTER = 'gpu_depth_filter_v1';
const PROG_NORMAL = 'gpu_depth_normal_v1';
const PROG_POINTS = 'gpu_depth_points_v1';
const PROG_MESH = 'gpu_depth_mesh_v1';
const PROG_SPLAT = 'gpu_depth_splat_v1';
const PROG_SCATTER = 'gpu_depth_particle_scatter_v1';

const DEFAULT_SNAP_THRESH_MM = 85.0;

function nowMs() {
  return (typeof performance !== 'undefined' && typeof performance.now === 'function')
    ? performance.now()
    : Date.now();
}

// Per-context shared fullscreen VAO, static 6-index quad IBO, and 1x1 white fallback tex.
const _ctxShared = new WeakMap();

function getSharedResources(gl) {
  let rec = _ctxShared.get(gl);
  if (rec) return rec;
  const fsVao = createFullscreenVao(gl);

  const quadVao = gl.createVertexArray();
  const quadIbo = gl.createBuffer();
  gl.bindVertexArray(quadVao);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, quadIbo);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array([0, 1, 2, 3, 4, 5]), gl.STATIC_DRAW);
  gl.bindVertexArray(null);

  const whiteTex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, whiteTex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texImage2D(
    gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE,
    new Uint8Array([255, 255, 255, 255])
  );
  gl.bindTexture(gl.TEXTURE_2D, null);

  rec = { fsVao, quadVao, quadIbo, whiteTex };
  _ctxShared.set(gl, rec);
  return rec;
}

// ---------------------------------------------------------------------------
// Shared GLSL snippet: temporal depth/normal/color sampling from GPU textures
// ---------------------------------------------------------------------------
const GPU_DEPTH_SAMPLE_GLSL = `
uniform sampler2D uDepthPrev;
uniform sampler2D uDepthCurr;
uniform sampler2D uNormalPrev;
uniform sampler2D uNormalCurr;
uniform ivec2 uGridSize;
uniform float uInterpAlpha;
uniform float uHasPrev;
uniform float uSnapThreshMm;

// Sample depth (mm) with discontinuity-aware temporal interpolation.
// Returns <= 0.0 when invalid; sets outBlend in [0, 1] (0 = prev, 1 = curr)
// and outInterped = true when smoothly interpolated between prev and curr.
float sampleInterpDepth(ivec2 ij, out float outBlend, out bool outInterped) {
  outBlend = 1.0;
  outInterped = false;
  if (ij.x < 0 || ij.y < 0 || ij.x >= uGridSize.x || ij.y >= uGridSize.y) return 0.0;
  vec4 dB = texelFetch(uDepthCurr, ij, 0);
  float zB = dB.r;
  if (zB < 1.0 || dB.a < 0.5) return 0.0;
  if (uHasPrev > 0.5 && uInterpAlpha < 0.999) {
    vec4 dA = texelFetch(uDepthPrev, ij, 0);
    float zA = dA.r;
    if (zA >= 1.0 && dA.a >= 0.5 && abs(zB - zA) < uSnapThreshMm) {
      outBlend = clamp(uInterpAlpha, 0.0, 1.0);
      outInterped = true;
      return mix(zA, zB, outBlend);
    }
  }
  return zB;
}

vec4 sampleInterpNormal(ivec2 ij, float blend, bool interped) {
  vec4 nB = texelFetch(uNormalCurr, ij, 0);
  if (interped) {
    vec4 nA = texelFetch(uNormalPrev, ij, 0);
    vec3 n = safeNormalize(mix(nA.xyz, nB.xyz, blend), nB.xyz);
    return vec4(n, mix(nA.a, nB.a, blend));
  }
  return nB;
}
`;

const GPU_COLOR_SAMPLE_GLSL = `
uniform sampler2D uColorPrev;
uniform sampler2D uColorCurr;
uniform vec4 uColorCropPrev; // (x0, y0, invBw, invBh) in depth pixel space
uniform vec4 uColorCropCurr;
uniform vec2 uColorScalePrev; // (contentW/allocW, contentH/allocH)
uniform vec2 uColorScaleCurr;
uniform vec2 uColorMaxPrev;
uniform vec2 uColorMaxCurr;
uniform float uHasColorCurr;
uniform float uHasColorPrev;
uniform float uIsIrGray;

vec3 sampleCropColor(
  sampler2D tex, vec2 ijF, vec4 crop, vec2 uvScale, vec2 uvMax
) {
  vec2 localUv = vec2((ijF.x + 0.5 - crop.x) * crop.z, (ijF.y + 0.5 - crop.y) * crop.w);
  vec2 uv = clamp(localUv, vec2(0.0), vec2(1.0)) * uvScale;
  uv = min(uv, uvMax);
  vec3 srgb = texture(tex, uv).rgb;
  // Hole-filled ToF dropout pixels (e.g. glasses lens / dark hair) can sample
  // masked-black (0,0,0) in depth-aligned color crops; grab nearest valid color.
  if (max(srgb.r, max(srgb.g, srgb.b)) < 0.015) {
    vec2 stepUv = vec2(crop.z, crop.w) * uvScale;
    vec3 acc = vec3(0.0);
    float wSum = 0.0;
    vec2 dirs[4] = vec2[4](vec2(1.0, 0.0), vec2(0.0, 1.0), vec2(1.0, 1.0), vec2(1.0, -1.0));
    for (int a = 0; a < 4; a++) {
      for (int s = 1; s <= 4; s++) {
        vec2 duv = dirs[a] * (float(s) * stepUv);
        vec3 cP = texture(tex, clamp(uv + duv, vec2(0.0), uvMax)).rgb;
        if (max(cP.r, max(cP.g, cP.b)) >= 0.02) {
          float w = 1.0 / float(s);
          acc += cP * w;
          wSum += w;
          break;
        }
      }
      for (int s = 1; s <= 4; s++) {
        vec2 duv = dirs[a] * (float(s) * stepUv);
        vec3 cN = texture(tex, clamp(uv - duv, vec2(0.0), uvMax)).rgb;
        if (max(cN.r, max(cN.g, cN.b)) >= 0.02) {
          float w = 1.0 / float(s);
          acc += cN * w;
          wSum += w;
          break;
        }
      }
    }
    if (wSum > 1e-4) {
      srgb = acc / wSum;
    }
  }
  if (uIsIrGray > 0.5) {
    float g = srgb.r;
    return vec3(g, g, g);
  }
  return srgb;
}

vec3 sampleInterpColorSrgb(vec2 ijF, float blend, bool interped) {
  if (uHasColorCurr < 0.5) return vec3(1.0);
  vec3 cB = sampleCropColor(uColorCurr, ijF, uColorCropCurr, uColorScaleCurr, uColorMaxCurr);
  if (interped && uHasColorPrev > 0.5) {
    vec3 cA = sampleCropColor(uColorPrev, ijF, uColorCropPrev, uColorScalePrev, uColorMaxPrev);
    return mix(cA, cB, blend);
  }
  return cB;
}
`;

const GPU_COLOR_MODE_HELPER = `
vec3 evalGpuColorMode(int mode, vec3 sensorCol, vec3 rgbSrgb, float zMeters, vec2 depthRangeM) {
  if (mode == 2) {
    return srgbToLinear(clamp(rgbSrgb, vec3(0.0), vec3(1.0)));
  }
  if (mode == 1) {
    // Hologram: luminous cyan-ice tint blended with sensor hue.
    return mix(sensorCol, vec3(0.11, 0.64, 0.98), 0.62) * 1.15;
  }
  if (mode == 3) {
    float span = max(depthRangeM.y - depthRangeM.x, 0.05);
    return depthRampLinear((zMeters - depthRangeM.x) / span);
  }
  if (mode == 4) {
    float l = dot(clamp(rgbSrgb, vec3(0.0), vec3(1.0)), vec3(0.299, 0.587, 0.114));
    return srgbToLinear(vec3(l, l * 1.02, min(1.0, l * 1.06)));
  }
  return sensorCol;
}
`;
// ---------------------------------------------------------------------------
// Pass 1: Flying-pixel rejection + 3x3 Joint-Bilateral + GPU One-Euro denoise
// ---------------------------------------------------------------------------
export const DEPTH_FILTER_FS = `${HEADER}
precision highp usampler2D;
${COMMON_MATH}

uniform usampler2D uRawDepth;
uniform sampler2D uPrevState;
uniform ivec2 uGridSize;
uniform float uDt;
uniform float uOneEuroOn;
uniform float uMinCutoff;
uniform float uBeta;
uniform float uOneEuroGateMm;
uniform float uBilateralOn;
uniform float uBilateralStrength;
uniform float uHoleFillRadius;
uniform float uSpatialSigmaMm;
uniform float uFlyingJumpMm;
uniform float uHasPrevState;

out vec4 fragColor;

float oneEuroAlpha(float cutoff, float dt) {
  float tau = 1.0 / max(2.0 * 3.14159265 * cutoff, 1e-4);
  return 1.0 / (1.0 + tau / max(dt, 0.004));
}

void main() {
  ivec2 ij = clamp(ivec2(gl_FragCoord.xy), ivec2(0), uGridSize - ivec2(1));
  float zRaw = float(texelFetch(uRawDepth, ij, 0).r);
  bool holeFilled = false;
  if (zRaw < 1.0) {
    // Opposing-side edge-preserving interior ToF dropout infill: requires valid
    // pixels on BOTH opposite sides of an axis (L+R, U+D, or diagonals) so
    // interior ToF holes (glasses lenses, dark hair, fabric specks up to 6 px
    // radius) seal cleanly without ever dilating silhouettes or bridging limbs.
    int rad = int(clamp(floor(uHoleFillRadius + 0.5), 0.0, 6.0));
    if (rad > 0) {
      float sumZ = 0.0;
      float sumW = 0.0;
      int pairHits = 0;
      float minSpan = 1e6;
      ivec2 axes[4] = ivec2[4](ivec2(1, 0), ivec2(0, 1), ivec2(1, 1), ivec2(1, -1));
      for (int a = 0; a < 4; a++) {
        ivec2 dir = axes[a];
        float zPos = 0.0;
        float dPos = 0.0;
        for (int s = 1; s <= 6; s++) {
          if (s > rad) break;
          ivec2 nb = ij + dir * s;
          if (nb.x < 0 || nb.y < 0 || nb.x >= uGridSize.x || nb.y >= uGridSize.y) break;
          float zn = float(texelFetch(uRawDepth, nb, 0).r);
          if (zn >= 1.0) {
            zPos = zn;
            dPos = float(s);
            break;
          }
        }
        if (zPos < 1.0) continue;

        float zNeg = 0.0;
        float dNeg = 0.0;
        for (int s = 1; s <= 6; s++) {
          if (s > rad) break;
          ivec2 nb = ij - dir * s;
          if (nb.x < 0 || nb.y < 0 || nb.x >= uGridSize.x || nb.y >= uGridSize.y) break;
          float zn = float(texelFetch(uRawDepth, nb, 0).r);
          if (zn >= 1.0) {
            zNeg = zn;
            dNeg = float(s);
            break;
          }
        }
        if (zNeg < 1.0) continue;

        float span = dPos + dNeg;
        bool narrowOk = (span <= 4.0) && (abs(zPos - zNeg) <= 45.0);
        bool wideOk = (span > 4.0) && (abs(zPos - zNeg) <= 60.0);
        if (narrowOk || wideOk) {
          float t = dPos / max(span, 1.0);
          float zInterp = mix(zPos, zNeg, t);
          float axisScale = (a >= 2) ? 0.7071 : 1.0;
          float w = axisScale / max(span, 1.0);
          sumZ += zInterp * w;
          sumW += w;
          pairHits++;
          minSpan = min(minSpan, span);
        }
      }
      // Require >= 2 opposing axes for multi-pixel gaps (prevents webbing between
      // open fingers or arm-to-torso gaps while still sealing interior ToF holes
      // and 1-px pinholes cleanly).
      bool okFill = (sumW > 1e-5) && ((minSpan <= 2.0 && pairHits >= 1) || (pairHits >= 2));
      if (okFill) {
        zRaw = sumZ / sumW;
        holeFilled = true;
      } else {
        fragColor = vec4(0.0);
        return;
      }
    } else {
      fragColor = vec4(0.0);
      return;
    }
  }

  // 1. Flying-pixel rejection: require >= 2 consistent cardinal neighbors.
  if (!holeFilled) {
    int consistent = 0;
    ivec2 offs[4] = ivec2[4](ivec2(-1, 0), ivec2(1, 0), ivec2(0, -1), ivec2(0, 1));
    for (int i = 0; i < 4; i++) {
      ivec2 nb = ij + offs[i];
      if (nb.x >= 0 && nb.y >= 0 && nb.x < uGridSize.x && nb.y < uGridSize.y) {
        float zn = float(texelFetch(uRawDepth, nb, 0).r);
        if (zn >= 1.0 && abs(zn - zRaw) <= uFlyingJumpMm) {
          consistent++;
        }
      }
    }
    if (consistent < 2) {
      fragColor = vec4(0.0);
      return;
    }
  }

  // 2. Curvature-preserving 3x3 Joint-Bilateral depth smooth (tight range
  // sigma <= 14 mm and 22 mm jump gate eliminate ToF jitter with ~0 mm
  // inward limb shrinkage, keeping multi-camera shells aligned).
  float zSmooth = zRaw;
  float bStr = clamp(max(uBilateralStrength, (uBilateralOn > 0.5) ? 0.45 : 0.0), 0.0, 1.0);
  if (bStr > 0.05) {
    float sig = clamp(uSpatialSigmaMm * mix(0.65, 1.0, bStr), 4.0, 14.0);
    float inv2Sig2 = 0.5 / (sig * sig);
    float sumZ = zRaw;
    float sumW = 1.0;
    for (int dy = -1; dy <= 1; dy++) {
      for (int dx = -1; dx <= 1; dx++) {
        if (dx == 0 && dy == 0) continue;
        ivec2 nb = ij + ivec2(dx, dy);
        if (nb.x < 0 || nb.y < 0 || nb.x >= uGridSize.x || nb.y >= uGridSize.y) continue;
        float zn = float(texelFetch(uRawDepth, nb, 0).r);
        if (zn < 1.0) continue;
        float dz = zn - zRaw;
        if (abs(dz) > 22.0) continue;
        float d2 = float(dx * dx + dy * dy);
        float wSpat = exp(-d2 * 0.55) * mix(0.35, 1.0, bStr);
        float wRange = exp(-(dz * dz) * inv2Sig2);
        float w = wSpat * wRange;
        sumZ += zn * w;
        sumW += w;
      }
    }
    zSmooth = sumZ / max(sumW, 1e-5);
  }

  // 3. GPU One-Euro temporal depth denoise (noise-only gate, default 12 mm,
  // so moving limbs bypass smoothing instead of lagging differently per camera).
  float zOut = zSmooth;
  float derivOut = 0.0;
  if (uOneEuroOn > 0.5 && uHasPrevState > 0.5) {
    vec4 prev = texelFetch(uPrevState, ij, 0);
    if (prev.a > 0.5 && prev.g >= 1.0 && abs(zSmooth - prev.g) < uOneEuroGateMm) {
      float dt = max(uDt, 0.004);
      float dx = (zSmooth - prev.g) / dt;
      float edx = mix(prev.b, dx, oneEuroAlpha(1.0, dt));
      float fc = uMinCutoff + uBeta * abs(edx);
      zOut = mix(prev.g, zSmooth, oneEuroAlpha(fc, dt));
      derivOut = clamp(edx, -10000.0, 10000.0);
    }
  }

  zOut = clamp(zOut, 0.0, 16000.0);
  fragColor = vec4(zOut, zOut, derivOut, 1.0);
}
`;

// ---------------------------------------------------------------------------
// Pass 2: Smooth optical-space normals + silhouette border factor
// ---------------------------------------------------------------------------
export const DEPTH_NORMAL_FS = `${HEADER}
${COMMON_MATH}
${UNPROJECT_UNIFORMS}

uniform sampler2D uFilteredDepth;
uniform ivec2 uGridSize;
uniform float uMaxEdgeM;
uniform float uNormalSmooth;

out vec4 fragColor;

bool fetchOpticalPos(ivec2 ij, out vec3 pOpt) {
  pOpt = vec3(0.0);
  if (ij.x < 0 || ij.y < 0 || ij.x >= uGridSize.x || ij.y >= uGridSize.y) return false;
  vec4 d = texelFetch(uFilteredDepth, ij, 0);
  if (d.a < 0.5 || d.r < 1.0) return false;
  float zm;
  return unprojectGridOptical(float(ij.x), float(ij.y), d.r, 0.0, pOpt, zm);
}

bool computeLocalNormal(ivec2 ij, out vec3 pC, out vec3 nOpt, out float borderFactor) {
  nOpt = vec3(0.0, 0.0, -1.0);
  borderFactor = 0.0;
  if (!fetchOpticalPos(ij, pC)) return false;

  vec3 pL, pR, pU, pD;
  bool hasL = fetchOpticalPos(ij + ivec2(-1, 0), pL) && length(pL - pC) <= uMaxEdgeM;
  bool hasR = fetchOpticalPos(ij + ivec2(1, 0), pR) && length(pR - pC) <= uMaxEdgeM;
  bool hasU = fetchOpticalPos(ij + ivec2(0, -1), pU) && length(pU - pC) <= uMaxEdgeM;
  bool hasD = fetchOpticalPos(ij + ivec2(0, 1), pD) && length(pD - pC) <= uMaxEdgeM;

  vec3 dX = (hasL && hasR) ? (pR - pL) : (hasR ? (pR - pC) : (hasL ? (pC - pL) : vec3(1.0, 0.0, 0.0)));
  vec3 dY = (hasU && hasD) ? (pD - pU) : (hasD ? (pD - pC) : (hasU ? (pC - pU) : vec3(0.0, 1.0, 0.0)));
  nOpt = safeNormalize(cross(dY, dX), vec3(0.0, 0.0, -1.0));
  if (nOpt.z > 0.0) nOpt = -nOpt;

  float validNb = (hasL ? 1.0 : 0.0) + (hasR ? 1.0 : 0.0) + (hasU ? 1.0 : 0.0) + (hasD ? 1.0 : 0.0);
  borderFactor = clamp(validNb * 0.25, 0.0, 1.0);
  return true;
}

void main() {
  ivec2 ij = clamp(ivec2(gl_FragCoord.xy), ivec2(0), uGridSize - ivec2(1));
  vec3 pC;
  vec3 nCenter;
  float borderFactor;
  if (!computeLocalNormal(ij, pC, nCenter, borderFactor)) {
    fragColor = vec4(0.0, 0.0, -1.0, 0.0);
    return;
  }

  // 3x3 edge-aware normal smoothing achieves glass-smooth shading without
  // shifting depth along camera rays (zero multi-camera shell separation).
  vec3 nOpt = nCenter;
  float ns = clamp(uNormalSmooth, 0.0, 1.0);
  if (ns > 0.01) {
    float edgeGate = min(uMaxEdgeM, 0.04);
    float edgeGate2 = edgeGate * edgeGate;
    float inv2Dist2 = 0.5 / (0.018 * 0.018);
    vec3 sumN = nCenter;
    float sumW = 1.0;
    for (int dy = -1; dy <= 1; dy++) {
      for (int dx = -1; dx <= 1; dx++) {
        if (dx == 0 && dy == 0) continue;
        vec3 pNb;
        vec3 nNb;
        float bNb;
        if (!computeLocalNormal(ij + ivec2(dx, dy), pNb, nNb, bNb)) continue;
        vec3 dp = pNb - pC;
        float dist2 = dot(dp, dp);
        if (dist2 > edgeGate2) continue;
        float cosN = clamp(dot(nNb, nCenter), 0.0, 1.0);
        if (cosN < 0.25) continue;
        float d2 = float(dx * dx + dy * dy);
        float w = exp(-d2 * 0.45) * exp(-dist2 * inv2Dist2) * (0.35 + 0.65 * cosN);
        sumN += nNb * w;
        sumW += w;
      }
    }
    vec3 nAvg = safeNormalize(sumN / max(sumW, 1e-5), nCenter);
    nOpt = safeNormalize(mix(nCenter, nAvg, ns), nCenter);
    if (nOpt.z > 0.0) nOpt = -nOpt;
  }

  // Multi-ring silhouette distance (up to 4 rings) for smooth multi-camera
  // MeshFusion feathering without a harsh 1-pixel border step.
  float borderRings = borderFactor;
  if (borderFactor > 0.99) {
    float minRing = 4.0;
    ivec2 dirs[4] = ivec2[4](ivec2(1, 0), ivec2(-1, 0), ivec2(0, 1), ivec2(0, -1));
    for (int d = 0; d < 4; d++) {
      for (int r = 2; r <= 4; r++) {
        vec3 pR;
        if (!fetchOpticalPos(ij + dirs[d] * r, pR) || length(pR - pC) > uMaxEdgeM * float(r) * 0.75) {
          minRing = min(minRing, float(r - 1));
          break;
        }
      }
    }
    borderRings = clamp(minRing * 0.25, 0.25, 1.0);
  }

  fragColor = vec4(nOpt, borderRings);
}
`;

// ---------------------------------------------------------------------------
// GPU Points Shader (direct depth/color/normal texture fetch, 0 CPU unpack)
// ---------------------------------------------------------------------------
export const GPU_POINTS_VS = `${HEADER}
${COMMON_MATH}
${COLOR_MODE_GLSL}
${GPU_COLOR_MODE_HELPER}
${UNPROJECT_UNIFORMS}
${GPU_DEPTH_SAMPLE_GLSL}
${GPU_COLOR_SAMPLE_GLSL}

uniform mat4 uViewProj;
uniform vec3 uCamPos;
uniform ivec4 uActiveRect; // (x0, y0, rectW, rectH)
uniform int uPass; // 0=core, 1=halo, 2=reflection, 3=particles
uniform int uColorMode;
uniform vec3 uSensorColor;
uniform vec2 uDepthRangeM;
uniform float uPointSize;
uniform float uProjScale;
uniform float uDpr;
uniform float uMaxPointSize;
uniform float uTime;
uniform float uBeamIntensity;
uniform float uWavePhase;
uniform float uSubsampleRefl;
uniform vec3 uRepel0;
uniform vec3 uRepel1;
uniform float uRepelRadius;
uniform float uRepelStrength;

out vec3 vColor;
out vec4 vMeta; // x=inFlight, y=arrivalGlint, z=zMeters, w=reflAlpha
out vec3 vWorldPos;
out vec3 vWorldNormal;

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

  int rw = max(uActiveRect.z, 1);
  int lx = gl_VertexID % rw;
  int ly = gl_VertexID / rw;
  ivec2 ij = ivec2(uActiveRect.x + lx, uActiveRect.y + ly);

  if (uPass == 2 && uSubsampleRefl > 0.5 && ((ij.x ^ ij.y) & 1) != 0) {
    return;
  }

  float blend = 1.0;
  bool interped = false;
  float zMm = sampleInterpDepth(ij, blend, interped);
  if (zMm < 1.0) return;

  vec3 pWorld;
  float zMeters;
  if (!unprojectPoint(float(ij.x), float(ij.y), zMm, 0.0, pWorld, zMeters)) {
    return;
  }

  vec3 rb = evalRebeam(float(ij.x), float(ij.y), pWorld.y);
  float localT = rb.x;
  float rawT = rb.y;
  float arrivalGlint = rb.z;
  if (uAssemble < 0.9999 && rawT <= 0.0005) return;
  float inFlight = (uAssemble < 0.9999) ? (1.0 - smoothstep(0.84, 1.0, rawT)) : 0.0;
  if (uPass == 0 && inFlight > 0.35 && (gl_VertexID & 3) != 0) return;

  vec3 pRender = (uAssemble < 0.9999) ? mix(uSensorOrigin, pWorld, localT) : pWorld;
  if (uPass == 3 && uRepelStrength > 0.0001 && uRepelRadius > 0.0001) {
    pRender += evalRepelOffset(pRender, uRepel0) + evalRepelOffset(pRender, uRepel1);
  }

  float reflAlpha = 1.0;
  if (uPass == 2) {
    if (pRender.y < -0.01) return;
    float h = max(pRender.y, 0.0);
    reflAlpha = exp(-h * 1.65) * 0.46;
    if (reflAlpha < 0.004) return;
    pRender.y = -pRender.y;
  }

  vec4 clip = uViewProj * vec4(pRender, 1.0);
  if (clip.w <= 0.03) return;
  gl_Position = clip;

  vec3 rgbSrgb = sampleInterpColorSrgb(vec2(ij), blend, interped);
  vec3 col = evalGpuColorMode(uColorMode, uSensorColor, rgbSrgb, zMeters, uDepthRangeM);
  float waveBand = exp(-pow(abs(fract(uWavePhase - rawT * 0.15) - 0.5) * 6.0, 2.0));
  col *= (1.0 + 0.18 * uBeamIntensity * waveBand);

  vec4 nSample = sampleInterpNormal(ij, blend, interped);
  vec3 nWorld = safeNormalize(uR_d2w * nSample.xyz, vec3(0.0, 1.0, 0.0));
  if (uPass == 2) nWorld.y = -nWorld.y;

  float dist = max(clip.w, 0.15);
  float basePx = (0.0115 * uPointSize) * (uProjScale / dist);
  float px = clamp(basePx, max(1.0, uDpr * 1.15), uMaxPointSize);
  if (uPass == 1) px = clamp(px * 1.9, 2.0 * uDpr, uMaxPointSize);
  else if (uPass == 2) px = clamp(px * 1.35, 1.5 * uDpr, uMaxPointSize);
  else if (uPass == 3) px = clamp(px * 1.6, 2.0 * uDpr, uMaxPointSize);

  gl_PointSize = px;
  vColor = col;
  vMeta = vec4(inFlight, arrivalGlint, zMeters, reflAlpha);
  vWorldPos = pRender;
  vWorldNormal = nWorld;
}
`;

export const GPU_POINTS_FS = `${HEADER}
${COMMON_MATH}
${LIGHTING_GLSL}
${DIRECT_OUT_GLSL}

in vec3 vColor;
in vec4 vMeta;
in vec3 vWorldPos;
in vec3 vWorldNormal;
out vec4 fragColor;

uniform int uPass;
uniform vec3 uCamPos;
uniform mat3 uInvViewRot;
uniform int uColorModeFs;
uniform float uColorGain;

void main() {
  vec2 c = gl_PointCoord - 0.5;
  float r2 = dot(c, c);
  if (r2 > 0.25) discard;

  vec3 col = (uColorModeFs == 2) ? (vColor * max(uColorGain, 0.1)) : vColor;
  if (uPass == 0) {
    vec3 N = safeNormalize(vWorldNormal, vec3(0.0, 1.0, 0.0));
    vec3 V = safeNormalize(uCamPos - vWorldPos, vec3(0.0, 0.0, 1.0));
    if (dot(N, V) < 0.0) N = -N;
    vec3 lit = applyCaptureLighting(col, vWorldPos, N, clamp(dot(N, V), 0.0, 1.0));
    lit += col * (vMeta.y * 0.65);
    fragColor = vec4(encodeSceneColor(lit), 1.0);
    return;
  }

  float radial = exp(-r2 * 14.0);
  if (uPass == 2) {
    float a = radial * vMeta.w;
    fragColor = vec4(encodeAdditiveColor(col * a), a);
    return;
  }
  if (uPass == 3) {
    float a = radial * 0.72;
    fragColor = vec4(encodeAdditiveColor(col * a), a);
    return;
  }
  // Pass 1: additive halo
  float halo = radial * (0.14 + 0.30 * vMeta.x + 0.45 * vMeta.y);
  fragColor = vec4(encodeAdditiveColor(col * halo), halo);
}
`;

// ---------------------------------------------------------------------------
// GPU Mesh Shader (zero-upload procedural quad triangles over activeRect)
// ---------------------------------------------------------------------------
export const GPU_MESH_VS = `${HEADER}
${COMMON_MATH}
${COLOR_MODE_GLSL}
${UNPROJECT_UNIFORMS}
${GPU_DEPTH_SAMPLE_GLSL}

uniform mat4 uView;
uniform mat4 uProj;
uniform mat4 uViewProj;
uniform ivec4 uActiveRect; // (x0, y0, rectW, rectH)
uniform int uPass; // 0 = opaque base (receded when uFuseOn), 1 = fusion blend
uniform float uFuseOn;
uniform float uFuseEps;
uniform float uMaxEdge;
uniform int uColorMode;
uniform vec3 uSensorColor;
uniform vec2 uDepthRangeM;
uniform mat3 uR_g2c;
uniform vec3 uT_g2c;
uniform vec4 uColorIntr;
uniform vec4 uColorDist0;
uniform vec4 uColorDist1;
uniform vec2 uColorSize;
uniform vec4 uCtexCrop;
uniform float uHasCtex;
uniform float uHasColorCalib;

out vec3 vWorldPos;
out vec3 vWorldNormal;
out vec4 vGridMeta; // xy=gridIj, z=blend, w=interped
out vec4 vMeshMeta; // x=depthM, y=border, zw=ctexUv

vec2 projectColorUvOpt(vec3 pOpt) {
  vec3 pc = uR_g2c * pOpt + uT_g2c;
  float invZ = 1.0 / max(abs(pc.z), 1e-5) * (pc.z >= 0.0 ? 1.0 : -1.0);
  float xn = pc.x * invZ;
  float yn = pc.y * invZ;
  float r2 = xn * xn + yn * yn;
  float r4 = r2 * r2;
  float r6 = r4 * r2;
  float num = 1.0 + uColorDist0.x * r2 + uColorDist0.y * r4 + uColorDist1.x * r6;
  float den = 1.0 + uColorDist1.y * r2 + uColorDist1.z * r4 + uColorDist1.w * r6;
  float rad = num / (abs(den) > 1e-6 ? den : 1.0);
  float p1 = uColorDist0.z;
  float p2 = uColorDist0.w;
  float xd = xn * rad + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn);
  float yd = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn;
  vec2 uvFull = vec2(
    (uColorIntr.x * xd + uColorIntr.z) / max(uColorSize.x, 1.0),
    (uColorIntr.y * yd + uColorIntr.w) / max(uColorSize.y, 1.0)
  );
  vec2 span = max(uCtexCrop.zw - uCtexCrop.xy, vec2(1e-5));
  return clamp((uvFull - uCtexCrop.xy) / span, vec2(0.0), vec2(1.0));
}

void main() {
  gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
  vWorldPos = vec3(0.0);
  vWorldNormal = vec3(0.0, 1.0, 0.0);
  vGridMeta = vec4(0.0, 0.0, 1.0, 0.0);
  vMeshMeta = vec4(0.0, 1.0, 0.0, 0.0);

  int quadId = gl_VertexID / 6;
  int vInQuad = gl_VertexID - quadId * 6;
  int qw = max(uActiveRect.z - 1, 1);
  int qy = quadId / qw;
  int qx = quadId - qy * qw;
  ivec2 ij00 = ivec2(uActiveRect.x + qx, uActiveRect.y + qy);
  ivec2 ij10 = ij00 + ivec2(1, 0);
  ivec2 ij01 = ij00 + ivec2(0, 1);
  ivec2 ij11 = ij00 + ivec2(1, 1);

  // Fast empty-quad early reject against uDepthCurr (skips uDepthPrev & xyTable
  // completely for ~65% empty background cells inside activeRect).
  vec4 d00 = texelFetch(uDepthCurr, ij00, 0);
  vec4 d10 = texelFetch(uDepthCurr, ij10, 0);
  vec4 d01 = texelFetch(uDepthCurr, ij01, 0);
  vec4 d11 = texelFetch(uDepthCurr, ij11, 0);
  float r00 = (d00.a >= 0.5 && d00.r >= 1.0) ? d00.r : 0.0;
  float r10 = (d10.a >= 0.5 && d10.r >= 1.0) ? d10.r : 0.0;
  float r01 = (d01.a >= 0.5 && d01.r >= 1.0) ? d01.r : 0.0;
  float r11 = (d11.a >= 0.5 && d11.r >= 1.0) ? d11.r : 0.0;
  if ((r00 < 1.0 && r11 < 1.0) || (r10 < 1.0 && r01 < 1.0)) return;

  int tri = vInQuad / 3;
  int corner = vInQuad - tri * 3;

  // Choose shorter diagonal (matches CPU triangulateDepthGrid).
  bool useDiag0110 = (r10 >= 1.0 && r01 >= 1.0) &&
    (!(r00 >= 1.0 && r11 >= 1.0) || abs(r10 - r01) <= abs(r00 - r11));

  ivec2 c0, c1, c2;
  float rc0, rc1, rc2;

  if (useDiag0110) {
    if (tri == 0) {
      c0 = ij00; rc0 = r00;
      c1 = ij01; rc1 = r01;
      c2 = ij10; rc2 = r10;
    } else {
      c0 = ij10; rc0 = r10;
      c1 = ij01; rc1 = r01;
      c2 = ij11; rc2 = r11;
    }
  } else {
    if (tri == 0) {
      c0 = ij00; rc0 = r00;
      c1 = ij01; rc1 = r01;
      c2 = ij11; rc2 = r11;
    } else {
      c0 = ij00; rc0 = r00;
      c1 = ij11; rc1 = r11;
      c2 = ij10; rc2 = r10;
    }
  }

  if (rc0 < 1.0 || rc1 < 1.0 || rc2 < 1.0) return;

  float bc0 = 1.0, bc1 = 1.0, bc2 = 1.0;
  bool ic0 = false, ic1 = false, ic2 = false;
  float zc0 = rc0, zc1 = rc1, zc2 = rc2;
  if (uHasPrev > 0.5 && uInterpAlpha < 0.999) {
    zc0 = sampleInterpDepth(c0, bc0, ic0);
    zc1 = sampleInterpDepth(c1, bc1, ic1);
    zc2 = sampleInterpDepth(c2, bc2, ic2);
    if (zc0 < 1.0 || zc1 < 1.0 || zc2 < 1.0) return;
  }

  // Exact early depth-jump reject: |o_b - o_a| >= |z_b - z_a| always holds in
  // optical space, so cut silhouette triangles skip all uXyTable fetches.
  float maxEdgeMm = uMaxEdge * 1000.0;
  float dzMax = max(abs(zc1 - zc0), max(abs(zc2 - zc1), abs(zc0 - zc2)));
  if (dzMax > maxEdgeMm) return;

  ivec2 myC = (corner == 0) ? c0 : ((corner == 1) ? c1 : c2);
  float myZ = (corner == 0) ? zc0 : ((corner == 1) ? zc1 : zc2);
  float myB = (corner == 0) ? bc0 : ((corner == 1) ? bc1 : bc2);
  bool myI = (corner == 0) ? ic0 : ((corner == 1) ? ic1 : ic2);

  vec3 myOpt;
  float myM;
  if (!unprojectGridOptical(float(myC.x), float(myC.y), myZ, 0.0, myOpt, myM)) return;

  // Fast interior accept: for smooth interior quads (dzMax <= 45% of maxEdge
  // and grid lateral step well below maxEdge), skip the 2 neighbor xy fetches.
  float zMaxM = max(zc0, max(zc1, zc2)) * 0.001;
  float maxStep = max(uGridStep.x, uGridStep.y);
  float minF = max(min(uFocal.x, uFocal.y), 1.0);
  float latEst = (zMaxM * maxStep * 2.2) / minF;
  vec3 fallbackN = vec3(0.0, 0.0, -1.0);
  if (dzMax > maxEdgeMm * 0.45 || latEst > uMaxEdge * 0.35) {
    vec3 o0, o1, o2;
    float m0, m1, m2;
    if (corner == 0) { o0 = myOpt; m0 = myM; }
    else if (!unprojectGridOptical(float(c0.x), float(c0.y), zc0, 0.0, o0, m0)) return;
    if (corner == 1) { o1 = myOpt; m1 = myM; }
    else if (!unprojectGridOptical(float(c1.x), float(c1.y), zc1, 0.0, o1, m1)) return;
    if (corner == 2) { o2 = myOpt; m2 = myM; }
    else if (!unprojectGridOptical(float(c2.x), float(c2.y), zc2, 0.0, o2, m2)) return;

    vec3 e01 = o1 - o0;
    vec3 e12 = o2 - o1;
    vec3 e20 = o0 - o2;
    float maxEdge2 = uMaxEdge * uMaxEdge;
    if (dot(e01, e01) > maxEdge2 || dot(e12, e12) > maxEdge2 || dot(e20, e20) > maxEdge2) {
      return;
    }
    fallbackN = cross(e01, -e20);
  }

  vec3 myP = uR_d2w * myOpt + uT_d2w;
  if (uShellSep > 0.0001) {
    vec3 pullDir = safeNormalize(vec3(uSensorOrigin.x, 0.0, uSensorOrigin.z), vec3(0.0, 0.0, 1.0));
    myP += pullDir * uShellSep;
  }

  vec4 nSample = sampleInterpNormal(myC, myB, myI);
  vec3 nWorld = safeNormalize(uR_d2w * nSample.xyz, safeNormalize(uR_d2w * fallbackN, vec3(0.0, 1.0, 0.0)));

  vec2 ctexUv = (uHasCtex > 0.5 && uHasColorCalib > 0.5) ? projectColorUvOpt(myOpt) : vec2(0.0);
  if (uPass == 0 && uFuseOn > 0.5 && uFuseEps > 0.0) {
    vec4 mv = uView * vec4(myP, 1.0);
    float len = length(mv.xyz);
    if (len > 1e-5) {
      mv.xyz *= (len + uFuseEps) / len;
    }
    gl_Position = uProj * mv;
  } else {
    gl_Position = uViewProj * vec4(myP, 1.0);
  }
  vWorldPos = myP;
  vWorldNormal = nWorld;
  vGridMeta = vec4(vec2(myC), myB, myI ? 1.0 : 0.0);
  vMeshMeta = vec4(myM, nSample.a, ctexUv);
}
`;

export const GPU_MESH_FS = `${HEADER}
${COMMON_MATH}
${LIGHTING_GLSL}
${DIRECT_OUT_GLSL}
${COLOR_MODE_GLSL}
${GPU_COLOR_MODE_HELPER}
${GPU_COLOR_SAMPLE_GLSL}

in vec3 vWorldPos;
in vec3 vWorldNormal;
in vec4 vGridMeta;
in vec4 vMeshMeta;
out vec4 fragColor;

uniform vec3 uCamPos;
uniform int uColorMode;
uniform vec3 uSensorColor;
uniform vec2 uDepthRangeM;
uniform sampler2D uCtexTex;
uniform vec2 uCtexUvScale;
uniform vec2 uCtexUvMax;
uniform float uHasCtex;
uniform float uColorGain;
uniform int uPass; // 0 = opaque, 1 = fusion blend
uniform float uFusionAnglePow;
uniform float uFuseFeather;
uniform float uFuseDebug;
uniform vec2 uFuseFovCos;
uniform int uFuseCount;
uniform int uFuseSelf;
uniform vec3 uFusePos[${MAX_SHADER_SENSORS}];
uniform vec3 uFuseFwd[${MAX_SHADER_SENSORS}];
uniform vec3 uSensorOriginFs;

float evalGpuFusionAlpha(vec3 wp, vec3 nrm, float border) {
  if (uFuseSelf < 0 || uFuseCount < 2) return 1.0;
  float anglePow = max(uFusionAnglePow, 0.01);
  float wSelf = 0.0;
  float wTotal = 0.0;
  for (int i = 0; i < ${MAX_SHADER_SENSORS}; i++) {
    if (i >= uFuseCount) break;
    vec3 toCam = uFusePos[i] - wp;
    float dist = max(length(toCam), 1e-6);
    toCam /= dist;
    float w = pow(max(abs(dot(nrm, toCam)), 1e-6), anglePow);
    if (i == uFuseSelf) {
      w *= border;
      wSelf = w;
    } else {
      float inCone = smoothstep(uFuseFovCos.x, uFuseFovCos.y, dot(-toCam, uFuseFwd[i]));
      w *= inCone;
    }
    wTotal += w;
  }
  if (wTotal <= 1e-6) return border;
  return clamp(wSelf / wTotal, 0.0, 1.0);
}

void main() {
  vec3 N = safeNormalize(vWorldNormal, vec3(0.0, 1.0, 0.0));
  vec3 V = safeNormalize(uCamPos - vWorldPos, vec3(0.0, 0.0, 1.0));
  if (dot(N, V) < 0.0) N = -N;

  vec3 rgbSrgb;
  if (uHasCtex > 0.5) {
    vec2 uv = min(clamp(vMeshMeta.zw, vec2(0.0), vec2(1.0)) * uCtexUvScale, uCtexUvMax);
    rgbSrgb = texture(uCtexTex, uv).rgb;
  } else {
    rgbSrgb = sampleInterpColorSrgb(vGridMeta.xy, vGridMeta.z, vGridMeta.w > 0.5);
  }

  vec3 baseCol = evalGpuColorMode(uColorMode, uSensorColor, rgbSrgb, vMeshMeta.x, uDepthRangeM);
  if (uColorMode == 2) {
    baseCol *= max(uColorGain, 0.1);
  }
  vec3 lit = applyCaptureLighting(baseCol, vWorldPos, N, clamp(dot(N, V), 0.0, 1.0));

  if (uPass == 1) {
    float border = clamp(vMeshMeta.y * (4.0 / max(min(uFuseFeather, 6.0), 1.0)), 0.0, 1.0);
    float fuseA = evalGpuFusionAlpha(vWorldPos, N, border);
    if (uFuseDebug > 0.5) {
      fragColor = vec4(encodeSceneColor(vec3(fuseA, 1.0 - fuseA, 0.0)), 1.0);
    } else {
      fragColor = vec4(encodeSceneColor(lit), fuseA);
    }
    return;
  }

  fragColor = vec4(encodeSceneColor(lit), 1.0);
}
`;

// ---------------------------------------------------------------------------
// GPU Splats Shader (angular-footprint spacing + tangent-aligned surfels)
// ---------------------------------------------------------------------------
export const GPU_SPLAT_VS = `${HEADER}
${COMMON_MATH}
${COLOR_MODE_GLSL}
${GPU_COLOR_MODE_HELPER}
${UNPROJECT_UNIFORMS}
${GPU_DEPTH_SAMPLE_GLSL}
${GPU_COLOR_SAMPLE_GLSL}

uniform mat4 uView;
uniform mat4 uViewProj;
uniform vec3 uCamPos;
uniform ivec4 uActiveRect;
uniform float uMaxEdge;
uniform float uSplatScale;
uniform float uSplatAniso;
uniform float uProjScale;
uniform float uDpr;
uniform float uMaxPointSize;
uniform int uColorMode;
uniform vec3 uSensorColor;
uniform vec2 uDepthRangeM;

out vec3 vColor;
out vec3 vWorldPos;
out vec3 vWorldNormal;
out vec4 vSplatFrame; // xy=minorAxis2D, z=invMinorScale, w=border

void main() {
  gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
  gl_PointSize = 0.0;
  vColor = vec3(0.0);
  vWorldPos = vec3(0.0);
  vWorldNormal = vec3(0.0, 1.0, 0.0);
  vSplatFrame = vec4(1.0, 0.0, 1.0, 1.0);

  int rw = max(uActiveRect.z, 1);
  int lx = gl_VertexID % rw;
  int ly = gl_VertexID / rw;
  ivec2 ij = ivec2(uActiveRect.x + lx, uActiveRect.y + ly);

  float blend = 1.0;
  bool interped = false;
  float zMm = sampleInterpDepth(ij, blend, interped);
  if (zMm < 1.0) return;

  vec3 pWorld;
  float zMeters;
  if (!unprojectPoint(float(ij.x), float(ij.y), zMm, 0.0, pWorld, zMeters)) return;

  // Angular pixel footprint at this depth: bounds 4-neighbor spacing so steep
  // depth steps at wrists/shoulders/knees can never balloon into disc bubbles.
  float angStep = zMeters * max(uGridStep.x, uGridStep.y) / max(min(uFocal.x, uFocal.y), 120.0);
  float maxNbDist = min(uMaxEdge, max(angStep * 3.0, 0.016));

  // Take the tighter (min) valid neighbor distance along X and along Y so a
  // silhouette edge pixel uses its on-body neighbor rather than a depth jump.
  float minX = 1e9;
  float minY = 1e9;
  ivec2 nbs[4] = ivec2[4](ivec2(-1, 0), ivec2(1, 0), ivec2(0, -1), ivec2(0, 1));
  for (int i = 0; i < 4; i++) {
    float nbB;
    bool nbI;
    float zn = sampleInterpDepth(ij + nbs[i], nbB, nbI);
    if (zn >= 1.0) {
      vec3 pn;
      float mn;
      if (unprojectPoint(float(ij.x + nbs[i].x), float(ij.y + nbs[i].y), zn, 0.0, pn, mn)) {
        float d = length(pn - pWorld);
        if (d > 1e-4 && d <= maxNbDist) {
          if (i < 2) minX = min(minX, d);
          else minY = min(minY, d);
        }
      }
    }
  }
  bool hasX = minX < 1e8;
  bool hasY = minY < 1e8;
  float estSpacing = (hasX && hasY) ? (0.5 * (minX + minY)) : (hasX ? minX : (hasY ? minY : angStep));
  float spacing = clamp(estSpacing, angStep * 0.85, angStep * 1.65);

  vec4 clip = uViewProj * vec4(pWorld, 1.0);
  if (clip.w <= 0.03) return;
  gl_Position = clip;

  vec4 nSample = sampleInterpNormal(ij, blend, interped);
  float aniso = clamp(uSplatAniso, 0.0, 1.0);
  float maxRadiusM = min(min(uMaxEdge * 0.30, max(angStep * 2.1, 0.008)), 0.013);
  float radiusM = clamp(spacing * 0.68 * uSplatScale, 0.0025, maxRadiusM);

  float px = (radiusM * 2.0) * (uProjScale / max(clip.w, 0.12));
  gl_PointSize = clamp(px, max(1.5, uDpr * 1.5), uMaxPointSize);

  vec3 rgbSrgb = sampleInterpColorSrgb(vec2(ij), blend, interped);
  vColor = evalGpuColorMode(uColorMode, uSensorColor, rgbSrgb, zMeters, uDepthRangeM);
  vec3 nWorld = safeNormalize(uR_d2w * nSample.xyz, vec3(0.0, 1.0, 0.0));
  vec3 V = safeNormalize(uCamPos - pWorld, vec3(0.0, 0.0, 1.0));
  if (dot(nWorld, V) < 0.0) nWorld = -nWorld;

  // Tangent-aligned anisotropic surfel ellipse from view-space normal projection
  // with gentle minor-axis compression (>= 0.55) so surfels do not thin out.
  vec3 nView = safeNormalize(mat3(uView) * nWorld, vec3(0.0, 0.0, 1.0));
  vec2 tilt = vec2(nView.x, -nView.y);
  float tiltLen = length(tilt);
  vec2 minorDir = (tiltLen > 1e-4) ? (tilt / tiltLen) : vec2(1.0, 0.0);
  float cosTilt = clamp(abs(nView.z), 0.55, 1.0);
  float invMinor = mix(1.0, 1.0 / cosTilt, aniso * 0.80);

  vWorldNormal = nWorld;
  vWorldPos = pWorld;
  vSplatFrame = vec4(minorDir, invMinor, nSample.a);
}
`;

export const GPU_SPLAT_FS = `${HEADER}
${COMMON_MATH}
${LIGHTING_GLSL}
${DIRECT_OUT_GLSL}

in vec3 vColor;
in vec3 vWorldPos;
in vec3 vWorldNormal;
in vec4 vSplatFrame;
out vec4 fragColor;

uniform vec3 uCamPos;
uniform float uSplatSharp;
uniform float uSplatCore;
uniform int uSplatPass; // 0 = opaque core, 1 = soft gaussian blend
uniform int uColorModeFs;
uniform float uColorGain;

void main() {
  vec2 c = (gl_PointCoord - 0.5) * 2.0;
  vec2 minorDir = vSplatFrame.xy;
  vec2 majorDir = vec2(-minorDir.y, minorDir.x);
  float alongMinor = dot(c, minorDir) * vSplatFrame.z;
  float alongMajor = dot(c, majorDir);
  float r2 = alongMinor * alongMinor + alongMajor * alongMajor;
  if (r2 > 1.0) discard;

  vec3 N = safeNormalize(vWorldNormal, vec3(0.0, 1.0, 0.0));
  vec3 V = safeNormalize(uCamPos - vWorldPos, vec3(0.0, 0.0, 1.0));
  if (dot(N, V) < 0.0) N = -N;

  vec3 baseCol = (uColorModeFs == 2) ? (vColor * max(uColorGain, 0.1)) : vColor;
  vec3 lit = applyCaptureLighting(baseCol, vWorldPos, N, clamp(dot(N, V), 0.0, 1.0));
  if (uSplatPass == 0) {
    if (r2 > uSplatCore * uSplatCore) discard;
    fragColor = vec4(encodeSceneColor(lit), 1.0);
    return;
  }

  float g = exp(-r2 * max(uSplatSharp, 1.0)) * clamp(vSplatFrame.w, 0.25, 1.0);
  if (g < 0.01) discard;
  fragColor = vec4(encodeSceneColor(lit), g);
}
`;

// ---------------------------------------------------------------------------
// GPU Particle Home Scatter (MRT -> ParticleField _homePosTex + _homeColTex)
// ---------------------------------------------------------------------------
export const GPU_PARTICLE_SCATTER_VS = `${HEADER}
${COMMON_MATH}
${UNPROJECT_UNIFORMS}
${GPU_DEPTH_SAMPLE_GLSL}
${GPU_COLOR_SAMPLE_GLSL}

uniform ivec4 uActiveRect;
uniform int uHomeTexSize;
uniform int uSlotOffset;
uniform int uSlotSpan;
uniform float uSensorSalt;

out vec3 vHomePos;
out vec3 vHomeCol;

uint hashUint(uint x) {
  x ^= x >> 16u;
  x *= 0x85ebca6bu;
  x ^= x >> 13u;
  x *= 0xc2b2ae35u;
  x ^= x >> 16u;
  return x;
}

void main() {
  gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
  gl_PointSize = 0.0;
  vHomePos = vec3(0.0);
  vHomeCol = vec3(1.0);

  int rw = max(uActiveRect.z, 1);
  int lx = gl_VertexID % rw;
  int ly = gl_VertexID / rw;
  ivec2 ij = ivec2(uActiveRect.x + lx, uActiveRect.y + ly);

  float blend = 1.0;
  bool interped = false;
  float zMm = sampleInterpDepth(ij, blend, interped);
  if (zMm < 1.0) return;

  vec3 pWorld;
  float zMeters;
  if (!unprojectPoint(float(ij.x), float(ij.y), zMm, 0.0, pWorld, zMeters)) return;

  uint span = uint(max(uSlotSpan, 1));
  uint h = hashUint(uint(ij.x) * 73856093u ^ uint(ij.y) * 19349663u ^ uint(uSensorSalt * 997.0));
  int slot = uSlotOffset + int(h % span);
  int sz = max(uHomeTexSize, 1);
  int tx = slot % sz;
  int ty = (slot / sz) % sz;
  vec2 ndc = ((vec2(float(tx), float(ty)) + 0.5) / float(sz)) * 2.0 - 1.0;

  gl_Position = vec4(ndc, 0.0, 1.0);
  gl_PointSize = 1.0;
  vHomePos = pWorld;
  vHomeCol = sampleInterpColorSrgb(vec2(ij), blend, interped);
}
`;

export const GPU_PARTICLE_SCATTER_FS = `${HEADER}
in vec3 vHomePos;
in vec3 vHomeCol;

layout(location = 0) out vec4 outPos;
layout(location = 1) out vec4 outCol;

void main() {
  outPos = vec4(vHomePos, 1.0);
  outCol = vec4(clamp(vHomeCol, vec3(0.0), vec3(1.0)), 1.0);
}
`;

// ---------------------------------------------------------------------------
// Per-sensor GPU Depth-Texture State
// ---------------------------------------------------------------------------
export class DepthGpuState {
  constructor(gl) {
    this.gl = gl;
    this._disposed = false;
    this.gridW = 0;
    this.gridH = 0;
    this.stepU = 1;
    this.stepV = 1;
    this.count = 0;
    this.activeRect = [0, 0, 0, 0];
    this.isIrGray = false;
    this._syncKey = null;

    this._fmt = detectFloatRenderFormat(gl);
    this._supported = Boolean(
      this._fmt &&
      gl.R16UI !== undefined &&
      gl.RED_INTEGER !== undefined &&
      typeof gl.drawElementsInstanced === 'function'
    );

    this._rawDepthTex = null;
    this._depthSlots = [null, null]; // { tex, fbo }
    this._normalSlots = [null, null]; // { tex, fbo }
    this._colorSlots = [
      this._makeColorSlot(),
      this._makeColorSlot(),
    ];
    this._ctex = this._makeColorSlot();
    this._ctexNormCrop = [0, 0, 1, 1];
    this._ctexAgeFrames = 999;
    this._ctexFrameId = -1;
    this._ctexSynced = false;
    this._curr = 0;
    this._hasCurr = false;
    this._hasPrev = false;

    // Reusable raw-RGB scatter staging buffer (only allocated if raw-RGB CPV4 arrives).
    this._rawRgbScratch = null;

    // Cadence estimator for smooth 60/90/120 Hz temporal interpolation.
    this._frameArrivalMs = 0;
    this._prevArrivalMs = 0;
    this._cadenceMs = 33.33;
  }

  _makeColorSlot() {
    return {
      tex: null,
      allocW: 0,
      allocH: 0,
      contentW: 0,
      contentH: 0,
      crop: [0, 0, 1, 1], // [x0, y0, bw, bh] in depth pixels
      hasColor: false,
    };
  }

  isSupported() {
    return this._supported && !this._disposed;
  }

  hasContent() {
    return this._hasCurr && this.count > 0 && this.gridW > 0 && this.gridH > 0;
  }

  isCtexFresh(maxAgeFrames = 1) {
    return Boolean(
      this._ctex &&
      this._ctex.hasColor &&
      this._ctex.tex &&
      this._ctexAgeFrames <= maxAgeFrames
    );
  }

  /**
   * True when the currently loaded 1536P CTEX bitmap arrived on this exact
   * depth frame (`age === 0`) AND the wire header flagged `FLAG_V4_TEXTURE_SYNCED`
   * (0 ms shutter lag from parallel worker-pool encoding).
   */
  isCtexExactMatch() {
    return Boolean(
      this._ctex &&
      this._ctex.hasColor &&
      this._ctex.tex &&
      this._ctexAgeFrames === 0 &&
      this._ctexSynced
    );
  }

  _allocGridTextures(w, h) {
    if (this.gridW === w && this.gridH === h && this._rawDepthTex) return true;
    this._destroyGridTextures();
    const gl = this.gl;
    const fmt = this._fmt;
    if (!fmt) return false;

    const prevFbo = gl.getParameter(gl.FRAMEBUFFER_BINDING);
    try {
      const raw = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, raw);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16UI, w, h, 0, gl.RED_INTEGER, gl.UNSIGNED_SHORT, null);
      gl.bindTexture(gl.TEXTURE_2D, null);
      this._rawDepthTex = raw;

      const makeTarget = (targetFmt) => {
        const tex = createDataTexture(
          gl, w, h, targetFmt.internalFormat, targetFmt.format, targetFmt.type, null
        );
        const fbo = gl.createFramebuffer();
        gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
        const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
        if (!ok) {
          gl.deleteFramebuffer(fbo);
          gl.deleteTexture(tex);
          return null;
        }
        return { tex, fbo };
      };

      const tryAllocSlots = (targetFmt) => {
        for (let i = 0; i < 2; i++) {
          this._depthSlots[i] = makeTarget(targetFmt);
          this._normalSlots[i] = makeTarget(targetFmt);
          if (!this._depthSlots[i] || !this._normalSlots[i]) {
            for (let j = 0; j <= i; j++) {
              if (this._depthSlots[j]) {
                gl.deleteFramebuffer(this._depthSlots[j].fbo);
                gl.deleteTexture(this._depthSlots[j].tex);
                this._depthSlots[j] = null;
              }
              if (this._normalSlots[j]) {
                gl.deleteFramebuffer(this._normalSlots[j].fbo);
                gl.deleteTexture(this._normalSlots[j].tex);
                this._normalSlots[j] = null;
              }
            }
            return false;
          }
        }
        return true;
      };

      let allocated = tryAllocSlots(fmt);
      // Mobile GPUs (Android/Mali/Pixel Fold) can report EXT_color_buffer_float
      // while failing RGBA32F FBO completeness; fall back cleanly to RGBA16F.
      if (!allocated && !fmt.isHalf && gl.RGBA16F !== undefined && gl.HALF_FLOAT !== undefined) {
        if (typeof gl.getExtension === 'function') {
          gl.getExtension('EXT_color_buffer_half_float');
        }
        const halfFmt = {
          internalFormat: gl.RGBA16F,
          format: gl.RGBA,
          type: gl.HALF_FLOAT,
          isHalf: true,
        };
        if (tryAllocSlots(halfFmt)) {
          this._fmt = halfFmt;
          allocated = true;
        }
      }
      if (!allocated) {
        this._destroyGridTextures();
        this._supported = false;
        return false;
      }

      this.gridW = w;
      this.gridH = h;
      this._hasCurr = false;
      this._hasPrev = false;
      return true;
    } finally {
      gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo);
    }
  }

  _uploadColorSlot(slot, bmp, rawRgba, bw, bh, crop) {
    const gl = this.gl;
    if (bw <= 0 || bh <= 0) {
      slot.hasColor = false;
      return;
    }
    if (!slot.tex) {
      slot.tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, slot.tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    } else {
      gl.bindTexture(gl.TEXTURE_2D, slot.tex);
    }
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);

    if (bw > slot.allocW || bh > slot.allocH) {
      const nextW = Math.max(slot.allocW, (bw + 63) & ~63);
      const nextH = Math.max(slot.allocH, (bh + 63) & ~63);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, nextW, nextH, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      slot.allocW = nextW;
      slot.allocH = nextH;
    }
    if (bmp) {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, bmp);
    } else if (rawRgba) {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, bw, bh, gl.RGBA, gl.UNSIGNED_BYTE, rawRgba);
    }
    gl.bindTexture(gl.TEXTURE_2D, null);
    slot.contentW = bw;
    slot.contentH = bh;
    slot.crop = crop ? [crop[0], crop[1], crop[2], crop[3]] : [0, 0, this.gridW, this.gridH];
    slot.hasColor = true;
  }

  /**
   * Upload a new `CPV4` (or dense `depthGrid`) frame into GPU textures and run
   * the lightweight 2-pass filter + normal computation ONCE for this frame.
   */
  uploadFrame(frame, calib, xyTex, opts = {}) {
    if (!this.isSupported() || !frame || !frame.depthGrid || !xyTex || !xyTex.tex) {
      return false;
    }
    const syncKey = opts.syncKey ?? frame.frameKey ?? null;
    if (syncKey !== null && this._syncKey === syncKey) {
      return this.hasContent();
    }

    const w = frame.gridW | 0;
    const h = frame.gridH | 0;
    if (w <= 0 || h <= 0 || frame.depthGrid.length < w * h) {
      this.count = 0;
      this._hasCurr = false;
      this._syncKey = syncKey;
      return false;
    }
    if (!this._allocGridTextures(w, h)) return false;

    const gl = this.gl;
    const now = nowMs();
    if (this._hasCurr && this._frameArrivalMs > 0) {
      const delta = now - this._frameArrivalMs;
      if (delta >= 12 && delta <= 120) {
        this._cadenceMs = this._cadenceMs * 0.75 + delta * 0.25;
      }
      this._prevArrivalMs = this._frameArrivalMs;
    }
    this._frameArrivalMs = now;

    // Flip double-buffer slot unconditionally so read (prevSlot) and write
    // (nextSlot) textures are NEVER the same attachment (avoids WebGL2
    // GL_INVALID_OPERATION feedback loop on frame 1).
    const prevSlot = this._curr;
    const nextSlot = 1 - this._curr;
    const hadPrevBefore = this._hasCurr;

    // 1. Upload R16UI depth grid in-place via texSubImage2D.
    gl.bindTexture(gl.TEXTURE_2D, this._rawDepthTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texSubImage2D(
      gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RED_INTEGER, gl.UNSIGNED_SHORT,
      frame.depthGrid.length === w * h ? frame.depthGrid : frame.depthGrid.subarray(0, w * h)
    );
    gl.bindTexture(gl.TEXTURE_2D, null);

    // 2. Upload cropped color texture (Worker-decoded ImageBitmap or raw RGB scatter).
    const cSlot = this._colorSlots[nextSlot];
    const crop = frame.colorCrop || [0, 0, w, h];
    if (frame.colorBitmap) {
      try {
        const bw = frame.colorBitmap.width | 0;
        const bh = frame.colorBitmap.height | 0;
        this._uploadColorSlot(cSlot, frame.colorBitmap, null, bw, bh, crop);
      } finally {
        if (!opts.keepColorBitmap) {
          if (typeof frame.colorBitmap.close === 'function') frame.colorBitmap.close();
          frame.colorBitmap = null;
        }
      }
    } else if (frame.rgb && frame.rgb.length > 0) {
      // Scatter raw RGB triples (in valid-pixel raster order) into active bbox RGBA8 texture.
      const ar = frame.activeRect || [0, 0, w, h];
      const rx = ar[0] | 0, ry = ar[1] | 0, rw = ar[2] | 0, rh = ar[3] | 0;
      if (rw > 0 && rh > 0) {
        const need = rw * rh * 4;
        if (!this._rawRgbScratch || this._rawRgbScratch.length < need) {
          this._rawRgbScratch = new Uint8Array(need);
        }
        const rgba = this._rawRgbScratch.subarray(0, need);
        rgba.fill(0);
        const grid = frame.depthGrid;
        const src = frame.rgb;
        let p = 0;
        const isGray = Boolean(frame.colorIrGray && src.length < frame.count * 3);
        for (let y = 0; y < h; y++) {
          const rowOff = y * w;
          for (let x = 0; x < w; x++) {
            if (grid[rowOff + x] !== 0) {
              if (x >= rx && x < rx + rw && y >= ry && y < ry + rh) {
                const dst = ((y - ry) * rw + (x - rx)) * 4;
                if (isGray) {
                  const g = src[p] || 0;
                  rgba[dst] = g; rgba[dst + 1] = g; rgba[dst + 2] = g; rgba[dst + 3] = 255;
                } else {
                  const p3 = p * 3;
                  rgba[dst] = src[p3] || 0;
                  rgba[dst + 1] = src[p3 + 1] || 0;
                  rgba[dst + 2] = src[p3 + 2] || 0;
                  rgba[dst + 3] = 255;
                }
              }
              p++;
            }
          }
        }
        this._uploadColorSlot(cSlot, null, rgba, rw, rh, [rx, ry, rw, rh]);
      } else {
        cSlot.hasColor = false;
      }
    } else if (!frame.colorJpeg) {
      cSlot.hasColor = false;
    }

    // Optional full-res CTEX texture bitmap with strict freshness / frame-skew
    // gating so delayed async CTEX JPEGs never trail across moving 3D geometry.
    if (frame.texture && frame.texture.bitmap) {
      let acceptedCtex = false;
      try {
        const hasBothFids = Number.isFinite(frame.frameId) && Number.isFinite(frame.texture.frameId);
        const fidSkewOk = !hasBothFids || Math.abs(frame.texture.frameId - frame.frameId) <= 2;
        if (fidSkewOk) {
          const bmp = frame.texture.bitmap;
          const bw = bmp.width | 0;
          const bh = bmp.height | 0;
          this._uploadColorSlot(this._ctex, bmp, null, bw, bh, null);
          if (frame.texture.crop && frame.texture.crop.length >= 4) {
            this._ctexNormCrop = frame.texture.crop.slice(0, 4);
          } else if (frame.texture.rect && calib && calib.color && calib.color.w > 0 && calib.color.h > 0) {
            const [tx0, ty0, tw, th] = frame.texture.rect;
            this._ctexNormCrop = [
              tx0 / calib.color.w,
              ty0 / calib.color.h,
              (tx0 + tw) / calib.color.w,
              (ty0 + th) / calib.color.h,
            ];
          } else {
            this._ctexNormCrop = [0, 0, 1, 1];
          }
          this._ctexAgeFrames = 0;
          this._ctexFrameId = Number.isFinite(frame.texture.frameId)
            ? frame.texture.frameId
            : (Number.isFinite(frame.frameId) ? frame.frameId : -1);
          this._ctexSynced = Boolean(frame.texture.synced);
          acceptedCtex = true;
        }
      } finally {
        if (typeof frame.texture.bitmap.close === 'function') frame.texture.bitmap.close();
        frame.texture.bitmap = null;
      }
      if (!acceptedCtex) {
        this._ctexAgeFrames = Math.min(999, this._ctexAgeFrames + 1);
        this._ctexSynced = false;
      }
    } else {
      this._ctexAgeFrames = Math.min(999, this._ctexAgeFrames + 1);
      this._ctexSynced = false;
    }

    // 3. Run Pass 1 (One-Euro + Joint-Bilateral + Flying-Pixel Reject) & Pass 2 (Normals).
    const shared = getSharedResources(gl);
    const prevFbo = gl.getParameter(gl.FRAMEBUFFER_BINDING);
    const prevVp = gl.getParameter(gl.VIEWPORT);
    const prevScissor = gl.isEnabled(gl.SCISSOR_TEST);
    try {
      gl.disable(gl.SCISSOR_TEST);
      gl.disable(gl.DEPTH_TEST);
      gl.depthMask(false);
      gl.disable(gl.BLEND);
      gl.disable(gl.CULL_FACE);
      gl.viewport(0, 0, w, h);
      gl.bindVertexArray(shared.fsVao);

      // Pass 1: DEPTH_FILTER_FS -> _depthSlots[nextSlot]
      const P1 = getCachedProgram(gl, PROG_FILTER, FULLSCREEN_VS, DEPTH_FILTER_FS);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this._depthSlots[nextSlot].fbo);
      gl.useProgram(P1.prog);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this._rawDepthTex);
      if (P1.u.uRawDepth != null) gl.uniform1i(P1.u.uRawDepth, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(
        gl.TEXTURE_2D,
        hadPrevBefore ? this._depthSlots[prevSlot].tex : shared.whiteTex
      );
      if (P1.u.uPrevState != null) gl.uniform1i(P1.u.uPrevState, 1);
      if (P1.u.uGridSize != null) gl.uniform2i(P1.u.uGridSize, w, h);
      if (P1.u.uDt != null) gl.uniform1f(P1.u.uDt, Math.max(0.008, this._cadenceMs * 0.001));
      const oneEuroOn = opts.gpuOneEuroEnabled !== false && !frame.isDemo;
      const bilatOn = (opts.meshSmoothing ?? 1) > 0;
      if (P1.u.uOneEuroOn != null) gl.uniform1f(P1.u.uOneEuroOn, oneEuroOn ? 1.0 : 0.0);
      if (P1.u.uMinCutoff != null) gl.uniform1f(P1.u.uMinCutoff, opts.gpuOneEuroMinCutoff ?? 4.5);
      if (P1.u.uBeta != null) gl.uniform1f(P1.u.uBeta, opts.gpuOneEuroBeta ?? 0.05);
      if (P1.u.uOneEuroGateMm != null) gl.uniform1f(P1.u.uOneEuroGateMm, opts.gpuOneEuroGateMm ?? 12.0);
      if (P1.u.uBilateralOn != null) gl.uniform1f(P1.u.uBilateralOn, bilatOn ? 1.0 : 0.0);
      if (P1.u.uBilateralStrength != null) gl.uniform1f(P1.u.uBilateralStrength, opts.bilateralStrength ?? 0.0);
      if (P1.u.uHoleFillRadius != null) gl.uniform1f(P1.u.uHoleFillRadius, opts.holeFillRadius ?? 0.0);
      if (P1.u.uSpatialSigmaMm != null) gl.uniform1f(P1.u.uSpatialSigmaMm, 12.0);
      if (P1.u.uFlyingJumpMm != null) gl.uniform1f(P1.u.uFlyingJumpMm, 80.0);
      if (P1.u.uHasPrevState != null) gl.uniform1f(P1.u.uHasPrevState, hadPrevBefore ? 1.0 : 0.0);
      gl.drawArrays(gl.TRIANGLES, 0, 3);

      // Pass 2: DEPTH_NORMAL_FS -> _normalSlots[nextSlot]
      const P2 = getCachedProgram(gl, PROG_NORMAL, FULLSCREEN_VS, DEPTH_NORMAL_FS);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this._normalSlots[nextSlot].fbo);
      gl.useProgram(P2.prog);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, xyTex.tex);
      if (P2.u.uXyTable != null) gl.uniform1i(P2.u.uXyTable, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this._depthSlots[nextSlot].tex);
      if (P2.u.uFilteredDepth != null) gl.uniform1i(P2.u.uFilteredDepth, 1);
      if (P2.u.uTexSize != null) gl.uniform2i(P2.u.uTexSize, xyTex.width, xyTex.height);
      if (P2.u.uGridSize != null) gl.uniform2i(P2.u.uGridSize, w, h);
      if (P2.u.uGridStep != null) gl.uniform2f(P2.u.uGridStep, frame.stepU || 1, frame.stepV || 1);
      const d = calib && calib.depth ? calib.depth : null;
      if (P2.u.uPrincipal != null) gl.uniform2f(P2.u.uPrincipal, d ? d.cx : 0, d ? d.cy : 0);
      if (P2.u.uFocal != null) gl.uniform2f(P2.u.uFocal, d ? d.fx : 1, d ? d.fy : 1);
      if (P2.u.uPinhole != null) gl.uniform1f(P2.u.uPinhole, opts.unprojection === 'pinhole' ? 1.0 : 0.0);
      if (P2.u.uNoiseScale != null) gl.uniform1f(P2.u.uNoiseScale, 0.0);
      if (P2.u.uDepthRangeMm != null) gl.uniform2f(P2.u.uDepthRangeMm, 1.0, 65535.0);
      if (P2.u.uMaxEdgeM != null) gl.uniform1f(P2.u.uMaxEdgeM, opts.meshMaxEdge ?? 0.08);
      if (P2.u.uNormalSmooth != null) gl.uniform1f(P2.u.uNormalSmooth, opts.normalSmooth ?? 0.0);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    } finally {
      gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo);
      if (prevVp && prevVp.length >= 4) {
        gl.viewport(prevVp[0], prevVp[1], prevVp[2], prevVp[3]);
      }
      if (prevScissor) gl.enable(gl.SCISSOR_TEST);
      restoreDefaultDrawState(gl);
    }

    this._curr = nextSlot;
    this._hasPrev = hadPrevBefore;
    this._hasCurr = true;
    this.stepU = Math.max(1, frame.stepU || 1);
    this.stepV = Math.max(1, frame.stepV || 1);
    this.count = frame.count | 0;
    this.isIrGray = Boolean(frame.colorIrGray);
    // Pad activeRect for bilateral / hole-fill / quad boundary safety.
    const pad = Math.max(1, Math.min(6, Math.ceil(opts.holeFillRadius || 0)));
    const ar = frame.activeRect || [0, 0, w, h];
    if (ar[2] > 0 && ar[3] > 0) {
      const x0 = Math.max(0, (ar[0] | 0) - pad);
      const y0 = Math.max(0, (ar[1] | 0) - pad);
      const x1 = Math.min(w, (ar[0] | 0) + (ar[2] | 0) + pad);
      const y1 = Math.min(h, (ar[1] | 0) + (ar[3] | 0) + pad);
      this.activeRect = [x0, y0, Math.max(0, x1 - x0), Math.max(0, y1 - y0)];
    } else {
      this.activeRect = [0, 0, 0, 0];
    }
    this._syncKey = syncKey;
    return this.hasContent();
  }

  getInterpAlpha(now = nowMs(), enabled = true) {
    if (!enabled || !this._hasPrev || this._cadenceMs <= 0) return 1.0;
    const elapsed = Math.max(0, now - this._frameArrivalMs);
    const a = elapsed / this._cadenceMs;
    return a >= 1.0 ? 1.0 : a;
  }

  bindSampleUniforms(gl, u, now = nowMs(), interpEnabled = true) {
    const shared = getSharedResources(gl);
    const cur = this._curr;
    const prv = 1 - cur;
    const dCur = this._depthSlots[cur];
    const dPrv = this._depthSlots[prv];
    const nCur = this._normalSlots[cur];
    const nPrv = this._normalSlots[prv];
    const cCur = this._colorSlots[cur];
    const cPrv = this._colorSlots[prv];

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, dPrv ? dPrv.tex : shared.whiteTex);
    if (u.uDepthPrev != null) gl.uniform1i(u.uDepthPrev, 1);

    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, dCur ? dCur.tex : shared.whiteTex);
    if (u.uDepthCurr != null) gl.uniform1i(u.uDepthCurr, 2);

    gl.activeTexture(gl.TEXTURE3);
    gl.bindTexture(gl.TEXTURE_2D, nPrv ? nPrv.tex : shared.whiteTex);
    if (u.uNormalPrev != null) gl.uniform1i(u.uNormalPrev, 3);

    gl.activeTexture(gl.TEXTURE4);
    gl.bindTexture(gl.TEXTURE_2D, nCur ? nCur.tex : shared.whiteTex);
    if (u.uNormalCurr != null) gl.uniform1i(u.uNormalCurr, 4);

    gl.activeTexture(gl.TEXTURE5);
    gl.bindTexture(gl.TEXTURE_2D, (cPrv && cPrv.hasColor && cPrv.tex) ? cPrv.tex : shared.whiteTex);
    if (u.uColorPrev != null) gl.uniform1i(u.uColorPrev, 5);

    gl.activeTexture(gl.TEXTURE6);
    gl.bindTexture(gl.TEXTURE_2D, (cCur && cCur.hasColor && cCur.tex) ? cCur.tex : shared.whiteTex);
    if (u.uColorCurr != null) gl.uniform1i(u.uColorCurr, 6);

    if (u.uGridSize != null) gl.uniform2i(u.uGridSize, this.gridW, this.gridH);
    if (u.uActiveRect != null) {
      gl.uniform4i(u.uActiveRect, this.activeRect[0], this.activeRect[1], this.activeRect[2], this.activeRect[3]);
    }
    if (u.uHasPrev != null) gl.uniform1f(u.uHasPrev, (interpEnabled && this._hasPrev) ? 1.0 : 0.0);
    if (u.uInterpAlpha != null) gl.uniform1f(u.uInterpAlpha, this.getInterpAlpha(now, interpEnabled));
    if (u.uSnapThreshMm != null) gl.uniform1f(u.uSnapThreshMm, DEFAULT_SNAP_THRESH_MM);

    const bindCrop = (slot, uCrop, uScale, uMax, uHas) => {
      if (uHas != null) gl.uniform1f(uHas, slot && slot.hasColor ? 1.0 : 0.0);
      if (!slot || !slot.hasColor) {
        if (uCrop != null) gl.uniform4f(uCrop, 0, 0, 1, 1);
        if (uScale != null) gl.uniform2f(uScale, 1, 1);
        if (uMax != null) gl.uniform2f(uMax, 1, 1);
        return;
      }
      const [x0, y0, bw, bh] = slot.crop;
      if (uCrop != null) gl.uniform4f(uCrop, x0, y0, 1.0 / Math.max(bw, 1), 1.0 / Math.max(bh, 1));
      const sx = slot.allocW > 0 ? slot.contentW / slot.allocW : 1.0;
      const sy = slot.allocH > 0 ? slot.contentH / slot.allocH : 1.0;
      if (uScale != null) gl.uniform2f(uScale, sx, sy);
      if (uMax != null) {
        const mx = slot.allocW > 0 ? (slot.contentW - 0.5) / slot.allocW : 1.0;
        const my = slot.allocH > 0 ? (slot.contentH - 0.5) / slot.allocH : 1.0;
        gl.uniform2f(uMax, Math.max(0, mx), Math.max(0, my));
      }
    };
    bindCrop(cPrv, u.uColorCropPrev, u.uColorScalePrev, u.uColorMaxPrev, u.uHasColorPrev);
    bindCrop(cCur, u.uColorCropCurr, u.uColorScaleCurr, u.uColorMaxCurr, u.uHasColorCurr);
    if (u.uIsIrGray != null) gl.uniform1f(u.uIsIrGray, this.isIrGray ? 1.0 : 0.0);
  }

  clear() {
    this.count = 0;
    this.activeRect = [0, 0, 0, 0];
    this._hasCurr = false;
    this._hasPrev = false;
    this._syncKey = null;
    this._colorSlots[0].hasColor = false;
    this._colorSlots[1].hasColor = false;
    this._ctex.hasColor = false;
    this._ctexAgeFrames = 999;
    this._ctexFrameId = -1;
    this._ctexSynced = false;
  }

  _destroyGridTextures() {
    const gl = this.gl;
    if (!gl) return;
    if (this._rawDepthTex) { gl.deleteTexture(this._rawDepthTex); this._rawDepthTex = null; }
    for (let i = 0; i < 2; i++) {
      if (this._depthSlots[i]) {
        gl.deleteFramebuffer(this._depthSlots[i].fbo);
        gl.deleteTexture(this._depthSlots[i].tex);
        this._depthSlots[i] = null;
      }
      if (this._normalSlots[i]) {
        gl.deleteFramebuffer(this._normalSlots[i].fbo);
        gl.deleteTexture(this._normalSlots[i].tex);
        this._normalSlots[i] = null;
      }
    }
    this.gridW = 0;
    this.gridH = 0;
  }

  dispose() {
    this._disposed = true;
    this._destroyGridTextures();
    const gl = this.gl;
    if (gl) {
      for (let i = 0; i < 2; i++) {
        if (this._colorSlots[i].tex) { gl.deleteTexture(this._colorSlots[i].tex); this._colorSlots[i].tex = null; }
      }
      if (this._ctex.tex) { gl.deleteTexture(this._ctex.tex); this._ctex.tex = null; }
    }
    this._rawRgbScratch = null;
  }
}

// ---------------------------------------------------------------------------
// Batched GPU Draw Passes (Zero GL Readbacks, Zero Dynamic Buffer Uploads)
// ---------------------------------------------------------------------------
export function drawGpuPointsPass(gl, items, ctx, opts = DEFAULT_RENDER_OPTIONS, passKind = 0, sensorCount = 1) {
  if (!items || items.length === 0) return;
  const P = getCachedProgram(gl, PROG_POINTS, GPU_POINTS_VS, GPU_POINTS_FS);
  const u = P.u;
  const shared = getSharedResources(gl);
  const now = nowMs();
  const interpOn = Boolean(opts.temporalInterp);

  try {
    if (passKind === 0) {
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LESS);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    } else if (passKind === 2) {
      gl.disable(gl.DEPTH_TEST);
      gl.depthMask(false);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
    } else {
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.depthMask(false);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
    }
    gl.disable(gl.CULL_FACE);

    gl.useProgram(P.prog);
    const captureMat = ctx.captureMat || IDENTITY_M4;
    const dpr = Math.max(ctx.dpr || 1, 0.5);
    const maxPt = getMaxPointSize(gl);
    const invViewRot = computeInvViewRot(ctx.view);

    if (u.uViewProj != null) gl.uniformMatrix4fv(u.uViewProj, false, ctx.viewProj);
    if (u.uCamPos != null) gl.uniform3f(u.uCamPos, ctx.camPos[0], ctx.camPos[1], ctx.camPos[2]);
    if (u.uInvViewRot != null) gl.uniformMatrix3fv(u.uInvViewRot, false, invViewRot);
    if (u.uPass != null) gl.uniform1i(u.uPass, passKind);
    if (u.uColorMode != null) gl.uniform1i(u.uColorMode, COLOR_MODE_MAP[opts.colorMode] ?? 0);
    if (u.uColorModeFs != null) gl.uniform1i(u.uColorModeFs, COLOR_MODE_MAP[opts.colorMode] ?? 0);
    if (u.uPointSize != null) gl.uniform1f(u.uPointSize, opts.pointSize ?? 1.0);
    if (u.uProjScale != null) gl.uniform1f(u.uProjScale, ctx.projScale);
    if (u.uDpr != null) gl.uniform1f(u.uDpr, dpr);
    if (u.uMaxPointSize != null) gl.uniform1f(u.uMaxPointSize, maxPt);
    if (u.uTime != null) gl.uniform1f(u.uTime, ctx.time || 0.0);
    if (u.uBeamIntensity != null) gl.uniform1f(u.uBeamIntensity, opts.beamIntensity ?? 1.0);
    if (u.uSubsampleRefl != null) gl.uniform1f(u.uSubsampleRefl, 1.0);

    const reps = opts.repellers;
    const hasReps = passKind === 3 && Array.isArray(reps) && reps.length > 0;
    const r0 = hasReps && reps[0] ? reps[0] : null;
    const r1 = hasReps && reps[1] ? reps[1] : null;
    if (u.uRepel0 != null) gl.uniform3f(u.uRepel0, r0 ? r0[0] : 1e6, r0 ? r0[1] : 1e6, r0 ? r0[2] : 1e6);
    if (u.uRepel1 != null) gl.uniform3f(u.uRepel1, r1 ? r1[0] : 1e6, r1 ? r1[1] : 1e6, r1 ? r1[2] : 1e6);
    if (u.uRepelRadius != null) gl.uniform1f(u.uRepelRadius, Math.max(0, opts.repelRadius ?? 0.18));
    if (u.uRepelStrength != null) {
      gl.uniform1f(u.uRepelStrength, hasReps ? Math.max(0, Math.min(opts.repelStrength ?? 0.0, 1.0)) : 0.0);
    }

    bindLightingUniforms(gl, u, ctx.lighting);
    bindDirectOutputUniforms(gl, u, ctx.directOutput, ctx.exposure ?? 1.0);
    gl.bindVertexArray(shared.fsVao);

    const [dMin, dMax] = getDepthRampRange(opts, false);
    if (u.uDepthRangeM != null) gl.uniform2f(u.uDepthRangeM, dMin, dMax);

    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      const gpu = it.depthGpu;
      if (!gpu || !gpu.hasContent() || !it.xyTex) continue;
      const nVerts = gpu.activeRect[2] * gpu.activeRect[3];
      if (nVerts <= 0) continue;

      bindUnprojectUniforms(gl, u, {
        isXyz: false,
        isDemo: false,
        stepU: gpu.stepU,
        stepV: gpu.stepV,
        calib: it.calib,
        xyTex: it.xyTex,
        transforms: it.transforms,
        slotIndex: it.slotIndex,
        opts,
        captureMat,
        texUnit: 0,
      });
      gpu.bindSampleUniforms(gl, u, now, interpOn);

      const col = resolveSensorColorLin(it.style, it.sensorId, it.slotIndex);
      if (u.uSensorColor != null) gl.uniform3f(u.uSensorColor, col[0], col[1], col[2]);
      if (u.uColorGain != null) gl.uniform1f(u.uColorGain, Number.isFinite(it.colorGain) ? it.colorGain : 1.0);
      if (u.uWavePhase != null) gl.uniform1f(u.uWavePhase, computeWavePhase(opts, it.slotIndex, sensorCount));

      gl.drawArrays(gl.POINTS, 0, nVerts);
    }
  } finally {
    gl.activeTexture(gl.TEXTURE0);
    restoreDefaultDrawState(gl);
  }
}

export function drawGpuMeshPass(gl, items, ctx, opts = DEFAULT_RENDER_OPTIONS, passKind = 0, fusionActive = false) {
  if (!items || items.length === 0) return;
  if (passKind === 1 && !fusionActive) return;

  const P = getCachedProgram(gl, PROG_MESH, GPU_MESH_VS, GPU_MESH_FS);
  const u = P.u;
  const shared = getSharedResources(gl);
  const now = nowMs();
  const interpOn = Boolean(opts.temporalInterp);

  try {
    gl.enable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    if (passKind === 0) {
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
    const captureMat = ctx.captureMat || IDENTITY_M4;
    if (u.uView != null) gl.uniformMatrix4fv(u.uView, false, ctx.view || IDENTITY_M4);
    if (u.uProj != null) gl.uniformMatrix4fv(u.uProj, false, ctx.proj || IDENTITY_M4);
    if (u.uViewProj != null) gl.uniformMatrix4fv(u.uViewProj, false, ctx.viewProj);
    if (u.uCamPos != null) gl.uniform3f(u.uCamPos, ctx.camPos[0], ctx.camPos[1], ctx.camPos[2]);
    if (u.uMaxEdge != null) gl.uniform1f(u.uMaxEdge, opts.meshMaxEdge ?? 0.08);
    if (u.uColorMode != null) gl.uniform1i(u.uColorMode, COLOR_MODE_MAP[opts.colorMode] ?? 0);
    if (u.uPass != null) gl.uniform1i(u.uPass, passKind);
    if (u.uFuseOn != null) gl.uniform1f(u.uFuseOn, fusionActive ? 1.0 : 0.0);
    if (u.uFuseEps != null) gl.uniform1f(u.uFuseEps, opts.fusionEps ?? 0.015);
    if (u.uFusionAnglePow != null) gl.uniform1f(u.uFusionAnglePow, opts.fusionAnglePow ?? 2.0);
    if (u.uFuseFeather != null) gl.uniform1f(u.uFuseFeather, opts.fusionFeather ?? 6.0);
    if (u.uFuseDebug != null) gl.uniform1f(u.uFuseDebug, opts.fusionDebug ? 1.0 : 0.0);
    if (u.uFuseFovCos != null) gl.uniform2f(u.uFuseFovCos, Math.cos(44 * Math.PI / 180), Math.cos(34 * Math.PI / 180));
    const [dMin, dMax] = getDepthRampRange(opts, false);
    if (u.uDepthRangeM != null) gl.uniform2f(u.uDepthRangeM, dMin, dMax);

    // Populate multi-camera fusion origins & forward axes in scene world space.
    const fusePos = new Float32Array(MAX_SHADER_SENSORS * 3);
    const fuseFwd = new Float32Array(MAX_SHADER_SENSORS * 3);
    const fuseSlotForItem = new Int32Array(items.length);
    fuseSlotForItem.fill(-1);
    let fuseCount = 0;
    const shellSep = opts.shellSeparation ?? 0.0;
    if (fusionActive) {
      for (let i = 0; i < items.length && fuseCount < MAX_SHADER_SENSORS; i++) {
        const it = items[i];
        if (!it.depthGpu || !it.depthGpu.hasContent() || !it.transforms) continue;
        const o = it.transforms.sensorOrigin;
        const f = it.transforms.sensorFwd;
        let ox = o[0], oy = o[1], oz = o[2];
        if (shellSep > 0.0001) {
          const pdLen = Math.hypot(ox, oz) || 1.0;
          ox += (ox / pdLen) * shellSep;
          oz += (oz / pdLen) * shellSep;
        }
        const off = fuseCount * 3;
        fusePos[off] = ox; fusePos[off + 1] = oy; fusePos[off + 2] = oz;
        fuseFwd[off] = f[0]; fuseFwd[off + 1] = f[1]; fuseFwd[off + 2] = f[2];
        fuseSlotForItem[i] = fuseCount;
        fuseCount++;
      }
    }
    if (u.uFuseCount != null) gl.uniform1i(u.uFuseCount, fuseCount);
    if (u.uFusePos != null) gl.uniform3fv(u.uFusePos, fusePos);
    if (u.uFuseFwd != null) gl.uniform3fv(u.uFuseFwd, fuseFwd);

    bindLightingUniforms(gl, u, ctx.lighting);
    bindDirectOutputUniforms(gl, u, ctx.directOutput, ctx.exposure ?? 1.0);
    gl.bindVertexArray(shared.fsVao);

    const allowTex = opts.meshTextureEnabled !== false && opts.colorMode === 'rgb' && !opts.irMode;

    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      const gpu = it.depthGpu;
      if (!gpu || !gpu.hasContent() || !it.xyTex) continue;
      const quads = Math.max(0, gpu.activeRect[2] - 1) * Math.max(0, gpu.activeRect[3] - 1);
      if (quads <= 0) continue;

      bindUnprojectUniforms(gl, u, {
        isXyz: false,
        isDemo: false,
        stepU: gpu.stepU,
        stepV: gpu.stepV,
        calib: it.calib,
        xyTex: it.xyTex,
        transforms: it.transforms,
        slotIndex: it.slotIndex,
        opts,
        captureMat,
        texUnit: 0,
      });
      gpu.bindSampleUniforms(gl, u, now, interpOn);

      const col = resolveSensorColorLin(it.style, it.sensorId, it.slotIndex);
      if (u.uSensorColor != null) gl.uniform3f(u.uSensorColor, col[0], col[1], col[2]);
      if (u.uColorGain != null) gl.uniform1f(u.uColorGain, Number.isFinite(it.colorGain) ? it.colorGain : 1.0);
      if (u.uFuseSelf != null) gl.uniform1i(u.uFuseSelf, fuseSlotForItem[i]);
      if (u.uSensorOriginFs != null) {
        const o = it.transforms.sensorOrigin;
        gl.uniform3f(u.uSensorOriginFs, o[0], o[1], o[2]);
      }

      const useCtex = Boolean(allowTex && gpu.isCtexFresh(1) && it.g2c && it.calib && it.calib.color);
      gl.activeTexture(gl.TEXTURE7);
      gl.bindTexture(gl.TEXTURE_2D, useCtex ? gpu._ctex.tex : shared.whiteTex);
      if (u.uCtexTex != null) gl.uniform1i(u.uCtexTex, 7);
      if (u.uHasCtex != null) gl.uniform1f(u.uHasCtex, useCtex ? 1.0 : 0.0);
      if (u.uHasColorCalib != null) gl.uniform1f(u.uHasColorCalib, useCtex ? 1.0 : 0.0);
      if (useCtex) {
        const cc = it.calib.color;
        if (u.uR_g2c != null) gl.uniformMatrix3fv(u.uR_g2c, false, it.g2c.R);
        if (u.uT_g2c != null) gl.uniform3f(u.uT_g2c, it.g2c.t[0], it.g2c.t[1], it.g2c.t[2]);
        if (u.uColorIntr != null) gl.uniform4f(u.uColorIntr, cc.fx, cc.fy, cc.cx, cc.cy);
        const cd = cc.dist || [];
        if (u.uColorDist0 != null) gl.uniform4f(u.uColorDist0, cd[0] || 0, cd[1] || 0, cd[2] || 0, cd[3] || 0);
        if (u.uColorDist1 != null) gl.uniform4f(u.uColorDist1, cd[4] || 0, cd[5] || 0, cd[6] || 0, cd[7] || 0);
        if (u.uColorSize != null) gl.uniform2f(u.uColorSize, cc.w || 1, cc.h || 1);
        const cr = gpu._ctexNormCrop;
        if (u.uCtexCrop != null) gl.uniform4f(u.uCtexCrop, cr[0], cr[1], cr[2], cr[3]);
        const sx = gpu._ctex.allocW > 0 ? gpu._ctex.contentW / gpu._ctex.allocW : 1.0;
        const sy = gpu._ctex.allocH > 0 ? gpu._ctex.contentH / gpu._ctex.allocH : 1.0;
        if (u.uCtexUvScale != null) gl.uniform2f(u.uCtexUvScale, sx, sy);
        if (u.uCtexUvMax != null) {
          gl.uniform2f(
            u.uCtexUvMax,
            Math.max(0, (gpu._ctex.contentW - 0.5) / Math.max(gpu._ctex.allocW, 1)),
            Math.max(0, (gpu._ctex.contentH - 0.5) / Math.max(gpu._ctex.allocH, 1))
          );
        }
      }

      gl.drawArrays(gl.TRIANGLES, 0, quads * 6);
    }
  } finally {
    gl.activeTexture(gl.TEXTURE0);
    restoreDefaultDrawState(gl);
  }
}

export function drawGpuSplatsPass(gl, items, ctx, opts = DEFAULT_RENDER_OPTIONS, passKind = 0) {
  if (!items || items.length === 0) return;
  const P = getCachedProgram(gl, PROG_SPLAT, GPU_SPLAT_VS, GPU_SPLAT_FS);
  const u = P.u;
  const shared = getSharedResources(gl);
  const now = nowMs();
  const interpOn = Boolean(opts.temporalInterp);

  try {
    gl.enable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    if (passKind === 0) {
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
    const captureMat = ctx.captureMat || IDENTITY_M4;
    const dpr = Math.max(ctx.dpr || 1, 0.5);
    const maxPt = getMaxPointSize(gl);
    if (u.uView != null) gl.uniformMatrix4fv(u.uView, false, ctx.view || IDENTITY_M4);
    if (u.uViewProj != null) gl.uniformMatrix4fv(u.uViewProj, false, ctx.viewProj);
    if (u.uCamPos != null) gl.uniform3f(u.uCamPos, ctx.camPos[0], ctx.camPos[1], ctx.camPos[2]);
    if (u.uMaxEdge != null) gl.uniform1f(u.uMaxEdge, opts.splatMaxEdge ?? 0.08);
    if (u.uSplatScale != null) gl.uniform1f(u.uSplatScale, opts.splatScale ?? 2.0);
    if (u.uSplatSharp != null) gl.uniform1f(u.uSplatSharp, opts.splatSharp ?? 3.5);
    if (u.uSplatCore != null) gl.uniform1f(u.uSplatCore, opts.splatCore ?? 0.55);
    if (u.uSplatPass != null) gl.uniform1i(u.uSplatPass, passKind);
    if (u.uProjScale != null) gl.uniform1f(u.uProjScale, ctx.projScale);
    if (u.uDpr != null) gl.uniform1f(u.uDpr, dpr);
    if (u.uMaxPointSize != null) gl.uniform1f(u.uMaxPointSize, maxPt);
    if (u.uColorMode != null) gl.uniform1i(u.uColorMode, COLOR_MODE_MAP[opts.colorMode] ?? 0);
    if (u.uColorModeFs != null) gl.uniform1i(u.uColorModeFs, COLOR_MODE_MAP[opts.colorMode] ?? 0);
    const [dMin, dMax] = getDepthRampRange(opts, false);
    if (u.uDepthRangeM != null) gl.uniform2f(u.uDepthRangeM, dMin, dMax);

    bindLightingUniforms(gl, u, ctx.lighting);
    if (u.uSplatAniso != null) gl.uniform1f(u.uSplatAniso, opts.splatAniso ?? 0.0);
    bindDirectOutputUniforms(gl, u, ctx.directOutput, ctx.exposure ?? 1.0);
    gl.bindVertexArray(shared.fsVao);

    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      const gpu = it.depthGpu;
      if (!gpu || !gpu.hasContent() || !it.xyTex) continue;
      const nVerts = gpu.activeRect[2] * gpu.activeRect[3];
      if (nVerts <= 0) continue;

      bindUnprojectUniforms(gl, u, {
        isXyz: false,
        isDemo: false,
        stepU: gpu.stepU,
        stepV: gpu.stepV,
        calib: it.calib,
        xyTex: it.xyTex,
        transforms: it.transforms,
        slotIndex: it.slotIndex,
        opts,
        captureMat,
        texUnit: 0,
      });
      gpu.bindSampleUniforms(gl, u, now, interpOn);

      const col = resolveSensorColorLin(it.style, it.sensorId, it.slotIndex);
      if (u.uSensorColor != null) gl.uniform3f(u.uSensorColor, col[0], col[1], col[2]);
      if (u.uColorGain != null) gl.uniform1f(u.uColorGain, Number.isFinite(it.colorGain) ? it.colorGain : 1.0);

      gl.drawArrays(gl.POINTS, 0, nVerts);
    }
  } finally {
    gl.activeTexture(gl.TEXTURE0);
    restoreDefaultDrawState(gl);
  }
}

/**
 * Scatter GPU depth-texture points directly into a `ParticleField`'s MRT home
 * FBO (`COLOR_ATTACHMENT0 = _homePosTex`, `COLOR_ATTACHMENT1 = _homeColTex`),
 * eliminating 29.5 MB/s of CPU `sampleWorldPoints` allocations.
 */
export function scatterGpuDepthToParticleHome(
  gl,
  items,
  particleField,
  captureMat = IDENTITY_M4,
  { reset = false, opts = DEFAULT_RENDER_OPTIONS } = {}
) {
  if (!gl || !items || items.length === 0 || !particleField) return false;
  if (typeof particleField.ensureHomeFbo !== 'function') return false;
  const targets = particleField.ensureHomeFbo();
  if (!targets || !targets.fbo) return false;

  let totalPts = 0;
  for (let i = 0; i < items.length; i++) {
    const g = items[i].depthGpu;
    if (g && g.hasContent()) totalPts += g.count;
  }
  if (totalPts <= 0) return false;

  const P = getCachedProgram(gl, PROG_SCATTER, GPU_PARTICLE_SCATTER_VS, GPU_PARTICLE_SCATTER_FS);
  const u = P.u;
  const shared = getSharedResources(gl);
  const S = targets.texSize;
  const cap = S * S;
  const prevFbo = gl.getParameter(gl.FRAMEBUFFER_BINDING);
  const prevVp = gl.getParameter(gl.VIEWPORT);
  const prevScissor = gl.isEnabled(gl.SCISSOR_TEST);
  const now = nowMs();

  try {
    gl.bindFramebuffer(gl.FRAMEBUFFER, targets.fbo);
    if (typeof gl.drawBuffers === 'function') {
      gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
    }
    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.DEPTH_TEST);
    gl.depthMask(false);
    gl.disable(gl.BLEND);
    gl.disable(gl.CULL_FACE);
    gl.viewport(0, 0, S, S);
    if (reset) {
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
    }

    gl.useProgram(P.prog);
    if (u.uHomeTexSize != null) gl.uniform1i(u.uHomeTexSize, S);
    gl.bindVertexArray(shared.fsVao);

    let offset = 0;
    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      const gpu = it.depthGpu;
      if (!gpu || !gpu.hasContent() || !it.xyTex) continue;
      const nVerts = gpu.activeRect[2] * gpu.activeRect[3];
      if (nVerts <= 0) continue;
      const span = Math.max(1, Math.floor((gpu.count / totalPts) * cap));

      bindUnprojectUniforms(gl, u, {
        isXyz: false,
        isDemo: false,
        stepU: gpu.stepU,
        stepV: gpu.stepV,
        calib: it.calib,
        xyTex: it.xyTex,
        transforms: it.transforms,
        slotIndex: it.slotIndex,
        opts,
        captureMat,
        texUnit: 0,
      });
      gpu.bindSampleUniforms(gl, u, now, Boolean(opts.temporalInterp));
      if (u.uSlotOffset != null) gl.uniform1i(u.uSlotOffset, offset);
      if (u.uSlotSpan != null) gl.uniform1i(u.uSlotSpan, Math.min(span, Math.max(1, cap - offset)));
      if (u.uSensorSalt != null) gl.uniform1f(u.uSensorSalt, (it.slotIndex + 1) * 1.37);

      gl.drawArrays(gl.POINTS, 0, nVerts);
      offset = Math.min(cap - 1, offset + span);
    }
  } finally {
    if (typeof gl.drawBuffers === 'function') {
      gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo);
    if (prevVp && prevVp.length >= 4) {
      gl.viewport(prevVp[0], prevVp[1], prevVp[2], prevVp[3]);
    }
    if (prevScissor) gl.enable(gl.SCISSOR_TEST);
    gl.activeTexture(gl.TEXTURE0);
    restoreDefaultDrawState(gl);
  }

  particleField.markHomeUpdatedFromGpu(totalPts, reset);
  return true;
}
