// Pure WebGL2 (GLSL ES 3.00) HDR studio shaders for Crypt.
// Generalized from the 3-camera Azure Kinect DK hologram studio to up to
// MAX_SHADER_SENSORS (8) sensors, shared world-space spotlight/flashlight
// lighting, and direct WebXR tone-mapped output.
//
// Note: POINT_VS / POINT_FS live in ./renderers/points.js.
//
// Invariants enforced across every program:
// - Explicit highp float, int, and sampler2D precision in both VS and FS.
// - No fixed-size array function parameters (avoids mobile/Pixel Fold driver bugs).
// - VS sampler2D count <= 1 (limit 3), interpolated output count <= 4 (limit 6).
// - Guarded safeNormalize, clamped dot/pow inputs, and isnan/isinf HDR sanitization.
// - Single AGX_GLSL definition per shader (COMPOSITE_FS uses AGX_GLSL; scene
//   fragment shaders use DIRECT_OUT_GLSL, which already includes AGX_GLSL).

import {
  HEADER,
  FULLSCREEN_VS,
  COMMON_MATH,
  AGX_GLSL,
  DIRECT_OUT_GLSL,
  UNPROJECT_UNIFORMS,
  LIGHTING_GLSL,
  WORLD_MORPH_GLSL,
  MAX_SHADER_SENSORS,
} from './shader_common.js';

export { FULLSCREEN_VS };

const MAX_TRIPOD_FEET = MAX_SHADER_SENSORS * 3;

// ---------------------------------------------------------------------------
// 1. Fullscreen cyclorama backdrop
// ---------------------------------------------------------------------------
export const SKY_VS = `${HEADER}
out vec2 vNdc;

void main() {
  vec2 pos = vec2(
    (gl_VertexID == 1) ? 3.0 : -1.0,
    (gl_VertexID == 2) ? 3.0 : -1.0
  );
  vNdc = pos;
  gl_Position = vec4(pos, 1.0, 1.0);
}
`;

export const SKY_FS = `${HEADER}
${COMMON_MATH}
${LIGHTING_GLSL}
${WORLD_MORPH_GLSL}
${DIRECT_OUT_GLSL}
in vec2 vNdc;
out vec4 fragColor;

uniform mat3 uInvViewRot;
uniform vec2 uTanHalfFov; // (1 / proj[0], 1 / proj[5])
uniform vec2 uProjOffset; // (proj[8], proj[9]); (0, 0) for symmetric desktop FOV
uniform vec3 uCamPos;
uniform vec3 uStageTint;

void main() {
  vec3 rayView = vec3(
    (vNdc.x + uProjOffset.x) * uTanHalfFov.x,
    (vNdc.y + uProjOffset.y) * uTanHalfFov.y,
    -1.0
  );
  vec3 dir = safeNormalize(uInvViewRot * rayView, vec3(0.0, 0.0, -1.0));

  vec3 col = evalCyclorama(dir, uCamPos, uStageTint) * evalRoomFactor();
  col = applySkyWorldMorph(col, dir);
  fragColor = vec4(encodeSceneColor(col), 1.0);
}
`;

// ---------------------------------------------------------------------------
// 2. Endless dark honed-basalt studio floor (y = 0)
// ---------------------------------------------------------------------------
export const FLOOR_VS = `${HEADER}
layout(location = 0) in vec2 aXz;

uniform mat4 uViewProj;

out vec3 vWorldPos;

void main() {
  vec3 wp = vec3(aXz.x, 0.0, aXz.y);
  vWorldPos = wp;
  gl_Position = uViewProj * vec4(wp, 1.0);
}
`;

export const FLOOR_FS = `${HEADER}
${COMMON_MATH}
${LIGHTING_GLSL}
${WORLD_MORPH_GLSL}
${DIRECT_OUT_GLSL}
in vec3 vWorldPos;
out vec4 fragColor;

const int MAX_SENSORS = ${MAX_SHADER_SENSORS};

uniform vec3 uCamPos;
uniform int uSensorCount;
uniform vec3 uSensorPos[${MAX_SHADER_SENSORS}];
uniform vec3 uSensorCol[${MAX_SHADER_SENSORS}];
uniform float uSensorActive[${MAX_SHADER_SENSORS}];
uniform vec3 uSensorBounce[${MAX_SHADER_SENSORS}];
uniform vec2 uTripodCenter[${MAX_SHADER_SENSORS}];
uniform float uSensorHasTripod[${MAX_SHADER_SENSORS}];
uniform vec2 uTripodFeet[${MAX_TRIPOD_FEET}];
uniform float uBounceGain;
uniform float uContactShadow;
uniform float uShellSep;
uniform float uAssemble;
uniform vec3 uFootL;
uniform vec3 uFootR;
uniform vec3 uStageTint;
uniform float uShowGrid; // 1.0 = show engraved rings/ticks/crosshair/pads, 0.0 = hide
uniform sampler2D uBasaltTex; // pre-baked tileable 256x256 RG8 (R=coarse grain, G=fine grain)

float sampleBasaltGrain(vec2 p, float dist) {
  vec2 uv = p * 0.35;
  vec2 rg = texture(uBasaltTex, uv).rg;
  float fineFade = 1.0 - smoothstep(4.5, 13.0, dist);
  return mix(rg.r, rg.g, 0.28 * fineFade);
}

float aaRing(float r, float radius, float halfWidth, float fw) {
  float d = abs(r - radius);
  float w = max(halfWidth, fw * 0.65);
  float cov = 1.0 - smoothstep(w - fw * 0.9, w + fw * 0.9, d);
  // Preserve perceived hairline energy at grazing distance.
  return cov * clamp(halfWidth / max(w, 1e-5), 0.42, 1.0);
}

float ggxSpec(vec3 N, vec3 V, vec3 L, float rough) {
  vec3 H = safeNormalize(V + L, N);
  float ndh = clamp(dot(N, H), 0.0, 1.0);
  float ndl = clamp(dot(N, L), 0.0, 1.0);
  float ndv = clamp(dot(N, V), 0.0, 1.0);
  float a = max(rough * rough, 0.01);
  float a2 = a * a;
  float denom = ndh * ndh * (a2 - 1.0) + 1.0;
  float D = a2 / max(3.14159265 * denom * denom, 1e-6);
  float k = (rough + 1.0) * (rough + 1.0) * 0.125;
  float gV = ndv / max(ndv * (1.0 - k) + k, 1e-5);
  float gL = ndl / max(ndl * (1.0 - k) + k, 1e-5);
  float vdh = clamp(dot(V, H), 0.0, 1.0);
  float F = 0.038 + 0.962 * pow(max(1.0 - vdh, 1e-6), 5.0);
  return (D * gV * gL * F * ndl) / max(4.0 * ndv * ndl + 0.002, 1e-4);
}

float radialTick(vec2 p, float r, float targetAzRad, float r0, float r1, float halfWidth, float fw) {
  vec2 dir = vec2(sin(targetAzRad), cos(targetAzRad));
  float along = dot(p, dir);
  float perp = abs(p.x * dir.y - p.y * dir.x);
  float inR = smoothstep(r0 - fw, r0 + fw, along) * (1.0 - smoothstep(r1 - fw, r1 + fw, along));
  float w = max(halfWidth, fw * 0.65);
  float inW = 1.0 - smoothstep(w - fw * 0.85, w + fw * 0.85, perp);
  return inR * inW * step(0.0, along) * clamp(halfWidth / max(w, 1e-5), 0.3, 1.0) * step(0.01, r);
}

float footAo(vec2 p, vec2 f) {
  vec2 d = p - f;
  float d2 = dot(d, d);
  return 0.58 * exp(-d2 / 0.0038) + 0.22 * exp(-d2 / 0.022);
}

void main() {
  vec2 p = vWorldPos.xz;
  float r = length(p);
  float dist = length(uCamPos - vWorldPos);
  float fw = clamp(fwidth(r), 0.0008, 0.12);

  // Honed-basalt mineral micro-grain and subtle normal perturbation (pre-baked RG8 tile).
  float g = sampleBasaltGrain(p, dist);
  float bumpFade = 1.0 - smoothstep(3.5, 12.0, dist);
  float gx = 0.0;
  float gz = 0.0;
  if (bumpFade > 0.001) {
    gx = sampleBasaltGrain(p + vec2(0.018, 0.0), dist) - g;
    gz = sampleBasaltGrain(p + vec2(0.0, 0.018), dist) - g;
  }
  vec3 N = safeNormalize(vec3(-gx * 0.65 * bumpFade, 1.0, -gz * 0.65 * bumpFade), vec3(0.0, 1.0, 0.0));
  vec3 V = safeNormalize(uCamPos - vWorldPos, vec3(0.0, 1.0, 0.0));
  float ndv = clamp(dot(N, V), 0.0, 1.0);

  // Soft stage pool so the capture platform reads distinctly inside an endless dark studio.
  float stagePool = exp(-r * r / 12.5);
  float innerPool = exp(-r * r / 2.8);
  vec3 baseAlbedo = mix(vec3(0.0085, 0.0102, 0.0132), vec3(0.0165, 0.0195, 0.0242), g);
  float rough = clamp(mix(0.35, 0.54, g) + 0.14 * smoothstep(3.0, 10.0, r), 0.28, 0.78);

  // Subtle architectural studio lighting (key, cool fill, crisp rim).
  vec3 Lkey = safeNormalize(vec3(0.48, 0.76, 0.44), vec3(0.0, 1.0, 0.0));
  vec3 Lfill = safeNormalize(vec3(-0.68, 0.46, 0.56), vec3(0.0, 1.0, 0.0));
  vec3 Lrim = safeNormalize(vec3(-0.22, 0.58, -0.78), vec3(0.0, 1.0, 0.0));

  vec3 col = baseAlbedo * (0.52 + 0.92 * stagePool + 0.35 * innerPool);
  float specMask = 0.25 + 0.75 * stagePool;
  col += vec3(0.95, 0.94, 0.92) * ggxSpec(N, V, Lkey, rough) * 0.16 * specMask;
  col += vec3(0.68, 0.82, 1.00) * ggxSpec(N, V, Lfill, rough) * 0.08 * specMask;
  col += vec3(0.80, 0.90, 1.00) * ggxSpec(N, V, Lrim, rough) * 0.14 * specMask;

  // Satin Fresnel lift toward the dark slate horizon.
  float fres = pow(max(1.0 - ndv, 1e-6), 4.0);
  col += vec3(0.008, 0.011, 0.015) * fres * (0.35 + 0.65 * stagePool);

  // Per-sensor ToF radial spill, colored floor bounce, radial ticks/pads, and tripod AO.
  float asmVis = smoothstep(0.05, 0.75, uAssemble);
  float spillRough = clamp(rough + 0.08, 0.3, 0.8);
  float gridVis = clamp(uShowGrid, 0.0, 1.0);
  vec3 ink = vec3(0.088, 0.108, 0.138);

  vec3 specSpill = vec3(0.0);
  vec3 bounceSum = vec3(0.0);
  vec3 activeBounceSum = vec3(0.0);
  float activeSum = 0.0;
  vec3 sensorMarkCol = vec3(0.0);
  float ao = 0.0;

  int count = clamp(uSensorCount, 0, MAX_SENSORS);
  for (int i = 0; i < MAX_SENSORS; i++) {
    if (i >= count) break;
    vec3 sPos = uSensorPos[i];
    vec3 sCol = uSensorCol[i];
    vec3 sBounce = uSensorBounce[i];
    float act = clamp(uSensorActive[i], 0.0, 1.0);
    float hasTripod = clamp(uSensorHasTripod[i], 0.0, 1.0);

    vec3 d = sPos - vWorldPos;
    float si = ggxSpec(N, V, safeNormalize(d, vec3(0.0, 1.0, 0.0)), spillRough) / (1.0 + 0.35 * dot(d, d));
    specSpill += sBounce * (si * act);

    vec3 fb = (i == 1) ? vec3(1.0, 0.0, 0.0) : ((i == 2) ? vec3(0.0, 0.0, -1.0) : vec3(0.0, 0.0, 1.0));
    vec2 sDir = safeNormalize(vec3(sPos.x, 0.0, sPos.z), fb).xz;
    vec2 ci = sDir * (0.14 + uShellSep);
    float bi = exp(-dot(p - ci, p - ci) / 0.62) * act;
    bounceSum += sBounce * bi;
    activeBounceSum += sBounce * act;
    activeSum += act;

    vec2 tc = uTripodCenter[i];
    if (gridVis > 0.0001) {
      float hasAz = step(0.01, dot(sPos.xz, sPos.xz));
      float az = atan(sDir.x, sDir.y);
      float ti = (radialTick(p, r, az, 1.96, 2.34, 0.0032, fw) +
                  radialTick(p, r, az, 0.95, 1.06, 0.0024, fw) * 0.65) * hasAz;
      float padi = (hasTripod > 0.001) ? (aaRing(length(p - tc), 0.14, 0.0022, fw) * 0.45 * hasTripod) : 0.0;
      sensorMarkCol += mix(ink * 0.55, sCol * 0.22, act) * (ti + padi);
    }

    if (hasTripod > 0.001) {
      int fi = i * 3;
      float tAo = 0.26 * exp(-dot(p - tc, p - tc) / 0.18);
      tAo += footAo(p, uTripodFeet[fi]) + footAo(p, uTripodFeet[fi + 1]) + footAo(p, uTripodFeet[fi + 2]);
      ao += tAo * hasTripod;
    }
  }

  // Normalize excess bounce only above 3 active sensors so <=3 matches the 3-cam studio identically.
  float multiNorm = min(1.0, 3.0 / max(activeSum, 1.0));
  col += specSpill * (0.20 * multiNorm);

  // Soft colored floor bounce glow beneath the hologram (shifts with shellSeparation).
  float wideGlow = exp(-r * r / 2.2) * (1.0 - 0.4 * clamp(uShellSep, 0.0, 1.0));
  vec3 avgBounce = activeBounceSum / max(activeSum, 1.0);
  float anyActive = clamp(activeSum, 0.0, 1.0);
  vec3 bounceCol = bounceSum * (0.052 * multiNorm) +
                   avgBounce * (wideGlow * 0.024 * anyActive);

  // Subtle foot-proximity glow (or soft contact shadow in RGB mode) when shells are fused.
  float fused = 1.0 - smoothstep(0.0, 0.25, uShellSep);
  float fLw = exp(-max(uFootL.y, 0.0) * 6.5) * exp(-dot(p - uFootL.xz, p - uFootL.xz) / 0.045);
  float fRw = exp(-max(uFootR.y, 0.0) * 6.5) * exp(-dot(p - uFootR.xz, p - uFootR.xz) / 0.045);
  float footProx = (fLw + fRw) * fused * anyActive * asmVis;
  bounceCol += avgBounce * (footProx * 0.065);
  col += bounceCol * (uBounceGain * asmVis);

  // Dim studio when desktop cursor spotlight or VR flashlight is active, and rake beam across basalt.
  float roomFactor = evalRoomFactor();
  float beamLight = evalSpotAndFlash(vWorldPos, N);
  col *= roomFactor;
  if (beamLight > 0.0001) {
    col += baseAlbedo * (beamLight * 1.65);
    if (uFlashOn > 0.001) {
      vec3 Lf = safeNormalize(uFlashPos - vWorldPos, vec3(0.0, 1.0, 0.0));
      float fc = uFlashOn * evalConeLight(
        vWorldPos, N, uFlashPos, uFlashDir, uFlashCosInner, uFlashCosOuter, uFlashIntensity, uFlashRange
      );
      col += vec3(0.96, 0.98, 1.0) * (ggxSpec(N, V, Lf, rough) * fc * 0.14);
    }
    if (uSpotOn > 0.001) {
      vec3 Ls = safeNormalize(uSpotPos - vWorldPos, vec3(0.0, 1.0, 0.0));
      float sc = uSpotOn * evalConeLight(
        vWorldPos, N, uSpotPos, uSpotDir, uSpotCosInner, uSpotCosOuter, uSpotIntensity, 0.0
      );
      col += vec3(0.96, 0.98, 1.0) * (ggxSpec(N, V, Ls, rough) * sc * 0.12);
    }
  }

  // Subtle dark contact AO under the subject's feet (stronger in RGB mode).
  float walkerAo = 1.0 - clamp(footProx * uContactShadow + exp(-r * r / 0.22) * uContactShadow * 0.35 * fused, 0.0, 0.65);
  col *= walkerAo;

  // Understated engraved metric calibration rings (0.50 m, 1.00 m, 2.18 m sensor ring).
  if (gridVis > 0.0001) {
    float ringFade = 1.0 - smoothstep(11.0, 24.0, dist);
    float r05 = aaRing(r, 0.50, 0.0030, fw);
    float r10 = aaRing(r, 1.00, 0.0036, fw);
    float r218 = aaRing(r, 2.18, 0.0044, fw);
    float r218Inner = aaRing(r, 2.135, 0.0018, fw) * 0.35;

    // Delicate center origin crosshair (0.09 m span, crisp gap at 0.02 m).
    float cxMask = (1.0 - smoothstep(0.0018, 0.0018 + fw * 1.4, abs(p.y))) *
                   smoothstep(0.018, 0.022, abs(p.x)) * (1.0 - smoothstep(0.075, 0.082, abs(p.x)));
    float czMask = (1.0 - smoothstep(0.0018, 0.0018 + fw * 1.4, abs(p.x))) *
                   smoothstep(0.018, 0.022, abs(p.y)) * (1.0 - smoothstep(0.075, 0.082, abs(p.y)));
    float originMark = clamp(cxMask + czMask, 0.0, 1.0);

    // Subtle 30-degree micro-ticks around the 1.00 m ring.
    float safePy = (abs(p.x) < 1e-6 && abs(p.y) < 1e-6) ? 1.0 : p.y;
    float ang = atan(p.x, safePy); // 0 = +Z, + = +X
    float sector = 0.52359878; // 30 deg
    float angMod = abs(mod(ang + sector * 0.5, sector) - sector * 0.5);
    float arcDist = angMod * max(r, 0.001);
    float tick30 = (1.0 - smoothstep(0.0018, 0.0018 + fw * 1.3, arcDist)) *
                   smoothstep(0.965 - fw, 0.965 + fw, r) * (1.0 - smoothstep(1.035 - fw, 1.035 + fw, r));

    // Subtle +Z forward walk-direction tick + tiny chevron at r = 1.00 m.
    float fwdTick = radialTick(p, r, 0.0, 0.93, 1.13, 0.0028, fw);
    vec2 chevP = vec2(abs(p.x), p.y - 1.16);
    float chevD = abs(chevP.y + chevP.x * 0.85);
    float fwdChev = (1.0 - smoothstep(0.0026, 0.0026 + fw * 1.3, chevD)) *
                    (1.0 - smoothstep(0.038, 0.044, chevP.x)) * step(-0.045, chevP.y);

    // Engraved metallic-slate ink (crisp, understated, zero neon grid).
    float engrave = r05 * 0.52 + r10 * 0.78 + (r218 * 0.90 + r218Inner) +
                    originMark * 0.60 + tick30 * 0.45 + (fwdTick * 0.80 + fwdChev * 0.92);
    float markGain = ringFade * gridVis * (roomFactor + beamLight * 0.85);
    col += (ink * clamp(engrave, 0.0, 1.25) + sensorMarkCol) * markGain;
  }

  // Soft contact-AO under each tripod's center and 3 exact feet.
  col *= (1.0 - clamp(ao, 0.0, 0.78));

  // Seamless distance fade into the exact cyclorama ray color (zero horizon seam).
  col = applyWorldMorph(col, vWorldPos, N, V);
  vec3 viewRay = safeNormalize(vWorldPos - uCamPos, vec3(0.0, 0.0, -1.0));
  vec3 skyCol = evalCyclorama(viewRay, uCamPos, uStageTint) * roomFactor;
  skyCol = applySkyWorldMorph(skyCol, viewRay);
  float fog = smoothstep(5.2, 24.0, r);
  fog = max(fog, smoothstep(14.0, 34.0, dist));
  col = mix(col, skyCol, fog);

  fragColor = vec4(encodeSceneColor(col), 1.0);
}
`;

// ---------------------------------------------------------------------------
// 3. Hardware PBR (Azure Kinect DK housing, tripod, cables, emissiveLens)
// ---------------------------------------------------------------------------
export const PBR_VS = `${HEADER}
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aColor;
layout(location = 3) in vec3 aMat; // metallic, roughness, emissive

uniform mat4 uViewProj;

out vec3 vWorldPos;
out vec3 vNormal;
out vec3 vColor;
out vec3 vMat;

void main() {
  vWorldPos = aPos;
  vNormal = aNormal;
  vColor = aColor;
  vMat = aMat;
  gl_Position = uViewProj * vec4(aPos, 1.0);
}
`;

export const PBR_FS = `${HEADER}
${COMMON_MATH}
${LIGHTING_GLSL}
${DIRECT_OUT_GLSL}
in vec3 vWorldPos;
in vec3 vNormal;
in vec3 vColor;
in vec3 vMat;
out vec4 fragColor;

uniform vec3 uCamPos;
uniform float uEmissiveScale;
uniform vec3 uLensPos;
uniform vec3 uLensColor;
uniform float uLensSpill;

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
  return F0 + (vec3(1.0) - F0) * pow(max(1.0 - clamp(cosTheta, 0.0, 1.0), 1e-6), 5.0);
}

vec3 fresnelSchlickRoughness(float cosTheta, vec3 F0, float rough) {
  return F0 + (max(vec3(1.0 - rough), F0) - F0) * pow(max(1.0 - clamp(cosTheta, 0.0, 1.0), 1e-6), 5.0);
}

vec3 evalLight(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 albedo, float metallic, float rough, vec3 F0) {
  float ndl = clamp(dot(N, L), 0.0, 1.0);
  if (ndl <= 0.0) return vec3(0.0);
  float ndv = clamp(dot(N, V), 0.0, 1.0);
  vec3 H = safeNormalize(V + L, N);
  float ndh = clamp(dot(N, H), 0.0, 1.0);
  float hdv = clamp(dot(H, V), 0.0, 1.0);

  float a = max(rough * rough, 0.0025);
  float a2 = a * a;
  float denom = ndh * ndh * (a2 - 1.0) + 1.0;
  float D = a2 / max(3.14159265 * denom * denom, 1e-6);

  float r1 = rough + 1.0;
  float k = (r1 * r1) * 0.125;
  float gV = ndv / max(ndv * (1.0 - k) + k, 1e-5);
  float gL = ndl / max(ndl * (1.0 - k) + k, 1e-5);
  float G = gV * gL;

  vec3 F = fresnelSchlick(hdv, F0);
  vec3 spec = min((D * G * F) / max(4.0 * ndv * ndl, 0.001), vec3(8.0));
  vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
  return (kD * albedo / 3.14159265 + spec) * radiance * ndl;
}

// Procedural studio softbox IBL for glossy obsidian visor and brushed gunmetal.
vec3 studioEnv(vec3 R, float rough) {
  float up = clamp(R.y * 0.5 + 0.5, 0.0, 1.0);
  vec3 base = mix(vec3(0.035, 0.042, 0.055), vec3(0.18, 0.22, 0.28), up);
  float sharp = mix(28.0, 2.2, rough);
  float horiz = exp(-R.y * R.y * mix(18.0, 3.0, rough));
  base += vec3(0.16, 0.20, 0.26) * horiz;

  // Two overhead studio softboxes + crisp side strip.
  vec3 sb1 = safeNormalize(vec3(0.45, 0.80, 0.40), vec3(0.0, 1.0, 0.0));
  vec3 sb2 = safeNormalize(vec3(-0.62, 0.58, -0.52), vec3(0.0, 1.0, 0.0));
  vec3 sb3 = safeNormalize(vec3(-0.55, 0.30, 0.78), vec3(0.0, 1.0, 0.0));
  float s1 = pow(max(clamp(dot(R, sb1), 0.0, 1.0), 1e-6), sharp);
  float s2 = pow(max(clamp(dot(R, sb2), 0.0, 1.0), 1e-6), sharp * 0.8);
  float s3 = pow(max(clamp(dot(R, sb3), 0.0, 1.0), 1e-6), sharp * 1.1);
  float gain = mix(2.2, 0.45, rough);
  base += vec3(1.00, 0.96, 0.91) * (s1 * gain);
  base += vec3(0.76, 0.88, 1.00) * (s2 * gain * 0.75);
  base += vec3(0.84, 0.92, 1.00) * (s3 * gain * 0.55);
  return base;
}

void main() {
  vec3 N = safeNormalize(vNormal, vec3(0.0, 1.0, 0.0));
  if (!gl_FrontFacing) N = -N;
  vec3 V = safeNormalize(uCamPos - vWorldPos, vec3(0.0, 0.0, 1.0));
  float ndv = clamp(dot(N, V), 0.0, 1.0);

  vec3 albedo = srgbToLinear(vColor);
  float metallic = clamp(vMat.x, 0.0, 1.0);
  float rough = clamp(vMat.y, 0.045, 1.0);
  float emissive = max(vMat.z, 0.0);

  vec3 F0 = mix(vec3(0.04), albedo, metallic);

  vec3 Lkey  = safeNormalize(vec3(0.48, 0.76, 0.44), vec3(0.0, 1.0, 0.0));
  vec3 Lfill = safeNormalize(vec3(-0.68, 0.46, 0.56), vec3(0.0, 1.0, 0.0));
  vec3 Lrim  = safeNormalize(vec3(-0.22, 0.58, -0.78), vec3(0.0, 1.0, 0.0));
  vec3 Lside = safeNormalize(vec3(0.78, 0.28, -0.56), vec3(0.0, 1.0, 0.0));

  vec3 lo = vec3(0.0);
  lo += evalLight(N, V, Lkey,  vec3(1.00, 0.96, 0.91) * 2.35, albedo, metallic, rough, F0);
  lo += evalLight(N, V, Lfill, vec3(0.74, 0.86, 1.00) * 1.15, albedo, metallic, rough, F0);
  lo += evalLight(N, V, Lrim,  vec3(0.86, 0.93, 1.00) * 1.85, albedo, metallic, rough, F0);
  lo += evalLight(N, V, Lside, vec3(0.90, 0.94, 1.00) * 0.85, albedo, metallic, rough, F0);

  // Studio hemisphere diffuse + glossy specular IBL.
  vec3 Fenv = fresnelSchlickRoughness(ndv, F0, rough);
  vec3 kD = (vec3(1.0) - Fenv) * (1.0 - metallic);
  float hemi = 0.5 + 0.5 * N.y;
  vec3 irr = mix(vec3(0.065, 0.078, 0.098), vec3(0.24, 0.28, 0.34), hemi);
  vec3 R = reflect(-V, N);
  vec3 specEnv = studioEnv(R, rough) * Fenv;

  // Subtle floor-contact AO for tripod feet and cables.
  float floorAo = mix(0.45, 1.0, smoothstep(0.0, 0.08, vWorldPos.y));
  // Gentle crisp silhouette rim so matte-charcoal tripods separate from dark basalt.
  float rim = pow(max(1.0 - ndv, 1e-6), 3.2) * (0.45 + 0.55 * hemi);
  vec3 rimLift = vec3(0.11, 0.14, 0.19) * rim * (1.0 - 0.5 * metallic) * (0.35 + 0.65 * rough);

  vec3 col = (lo + (kD * albedo * irr + specEnv) * floorAo + rimLift * floorAo) * evalRoomFactor();

  // Desktop cursor spotlight and VR flashlight (exact no-op when both are off).
  if (uFlashOn > 0.001 || uSpotOn > 0.001) {
    float beam = evalSpotAndFlash(vWorldPos, N);
    if (uFlashOn > 0.001) {
      vec3 toFrag = vWorldPos - uFlashPos;
      float dist = length(toFrag);
      vec3 Ld = toFrag / max(dist, 1e-5);
      float cone = smoothstep(uFlashCosOuter, max(uFlashCosInner, uFlashCosOuter + 1e-5), dot(Ld, uFlashDir));
      float atten = (uFlashRange > 0.0) ? clamp(1.0 - dist / uFlashRange, 0.0, 1.0) : 1.0;
      atten *= atten;
      float fRad = uFlashOn * uFlashIntensity * cone * atten;
      if (fRad > 0.0001) {
        col += evalLight(N, V, -Ld, vec3(0.98, 0.99, 1.0) * (fRad * 2.2), albedo, metallic, rough, F0);
      }
    }
    if (uSpotOn > 0.001) {
      vec3 toFrag = vWorldPos - uSpotPos;
      float dist = length(toFrag);
      vec3 Ld = toFrag / max(dist, 1e-5);
      float cone = smoothstep(uSpotCosOuter, max(uSpotCosInner, uSpotCosOuter + 1e-5), dot(Ld, uSpotDir));
      float sRad = uSpotOn * uSpotIntensity * cone;
      if (sRad > 0.0001) {
        col += evalLight(N, V, -Ld, vec3(0.98, 0.99, 1.0) * (sRad * 2.0), albedo, metallic, rough, F0);
      }
    }
    col += albedo * ((1.0 - metallic) * beam * 0.12 * floorAo);
  }

  // Tight local optical spill hugging only the active D0 ToF lens bezel (keeps visor jet-black).
  if (uLensSpill > 0.001) {
    vec3 toLens = uLensPos - vWorldPos;
    float d2 = dot(toLens, toLens);
    float att = exp(-d2 / 0.00016) * uLensSpill;
    col += uLensColor * (att * (0.10 + 0.18 * (1.0 - rough)));
  }

  // Active emissive accents (ToF lens ring, streaming LED, collar accent).
  col += albedo * (emissive * uEmissiveScale);

  fragColor = vec4(encodeSceneColor(col), 1.0);
}
`;

// ---------------------------------------------------------------------------
// 4. In-flight beamed point packets (Layer 1 of 4-layer beaming)
// ---------------------------------------------------------------------------
export const BEAM_PACKET_VS = `${HEADER}
${COMMON_MATH}
${UNPROJECT_UNIFORMS}

layout(location = 0) in vec2 aUv;      // u, v (uint16)
layout(location = 1) in vec2 aDepthIr; // cleanMm, ir16 (uint16)
layout(location = 2) in float aNoise;  // noiseDeltaMm (int16)
layout(location = 3) in vec4 aSeed;    // 4 normalized [0..1] stable per-slot seeds

uniform mat4 uViewProj;
uniform vec3 uCamPos;
uniform vec3 uBeamColor;
uniform float uTime;
uniform float uWavePhase;
uniform float uBeamIntensity;
uniform float uProjScale;
uniform float uDpr;

out vec3 vColor;
out float vAlpha;

void main() {
  vec3 pWorld;
  float zMeters;
  if (!unprojectPoint(aUv.x, aUv.y, aDepthIr.x, aNoise, pWorld, zMeters)) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    vColor = vec3(0.0);
    vAlpha = 0.0;
    return;
  }

  // 54% steady continuous stream + 46% cohesive synchronized ToF pulse-wave packets.
  bool isWave = aSeed.w >= 0.54;
  float s;
  float crest = 0.0;
  if (!isWave) {
    float speed = 0.36 + 0.30 * aSeed.y;
    s = fract(aSeed.x + uTime * speed);
  } else {
    float secondCrest = (aSeed.w > 0.78) ? 0.5 : 0.0;
    float spread = (aSeed.x - 0.5) * 0.17;
    s = fract(uWavePhase + secondCrest + spread);
    float d = spread / 0.085;
    crest = exp(-d * d * 2.2) * ((secondCrest > 0.1) ? 0.72 : 1.0);
  }

  // Keep packets strictly between physical D0 lens and exact target surface point.
  s = mix(0.006, 0.990, s);

  // During re-beam, never let packets fly past the crystallizing wavefront.
  float rbFade = 1.0;
  if (uAssemble < 0.9999) {
    vec3 rb = evalRebeam(aUv.x, aUv.y, pWorld.y);
    if (s > rb.x || rb.y <= 0.001) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      gl_PointSize = 0.0;
      vColor = vec3(0.0);
      vAlpha = 0.0;
      return;
    }
    rbFade = 0.65;
  }

  vec3 pos = mix(uSensorOrigin, pWorld, s);
  vec4 clip = uViewProj * vec4(pos, 1.0);
  if (clip.w <= 0.03) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    vColor = vec3(0.0);
    vAlpha = 0.0;
    return;
  }
  gl_Position = clip;

  // Smooth aperture fade so converging packets stay crisp near the D0 lens.
  float lensFade = smoothstep(0.006, 0.12, s);
  float endFade = 1.0 - smoothstep(0.955, 0.992, s);
  float dl = (s - 0.92) / 0.06;
  float landingBoost = exp(-(dl * dl)) * 0.45;
  float nearCamFade = smoothstep(0.05, 0.18, clip.w);

  float baseGain = isWave ? (0.20 + 0.36 * crest) : (0.13 + 0.15 * aSeed.z);
  float alpha = baseGain * (0.30 + 0.70 * lensFade) * endFade * (1.0 + landingBoost) *
                nearCamFade * uBeamIntensity * rbFade;
  // Slightly tame extreme lens convergence right at the aperture.
  alpha *= smoothstep(0.004, 0.028, s);

  float diam = isWave ? mix(0.0055, 0.0095, crest) : mix(0.0040, 0.0068, aSeed.z);
  float px = diam * uProjScale / max(clip.w, 0.28) + (isWave ? 1.25 : 0.9) * uDpr;
  gl_PointSize = clamp(px, 1.5 * uDpr, 7.5 * uDpr);

  vec3 col = mix(uBeamColor, vec3(0.92, 0.97, 1.0), crest * 0.38 + landingBoost * 0.28);
  vColor = sanitizeHdr(col);
  vAlpha = sanitizeScalar(alpha, 1.2);
}
`;

export const BEAM_PACKET_FS = `${HEADER}
${COMMON_MATH}
${DIRECT_OUT_GLSL}
in vec3 vColor;
in float vAlpha;
out vec4 fragColor;

void main() {
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(c, c);
  if (r2 > 1.0) discard;
  // Crisp bright pinpoint core with delicate optical halo.
  float core = exp(-r2 * 7.5);
  float soft = exp(-r2 * 2.6) * (1.0 - r2);
  float w = (0.68 * core + 0.32 * soft) * vAlpha;
  fragColor = vec4(encodeAdditiveColor(vColor * w), sanitizeScalar(w, 1.0));
}
`;

// ---------------------------------------------------------------------------
// 5. Gossamer optical projection rays (Layer 2, instanced GL_LINES)
// ---------------------------------------------------------------------------
export const BEAM_RAY_VS = `${HEADER}
${COMMON_MATH}
${UNPROJECT_UNIFORMS}

layout(location = 0) in float aEnd;    // divisor 0 (0 = lens, 1 = surface)
layout(location = 1) in vec2 aUv;      // divisor 1
layout(location = 2) in vec2 aDepthIr; // divisor 1
layout(location = 3) in float aNoise;  // divisor 1
layout(location = 4) in vec4 aSeed;    // divisor 1

uniform mat4 uViewProj;
uniform vec3 uBeamColor;

out vec3 vColor;
out float vT;
out float vSeed;

void main() {
  vec3 pWorld;
  float zMeters;
  if (!unprojectPoint(aUv.x, aUv.y, aDepthIr.x, aNoise, pWorld, zMeters)) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    vColor = vec3(0.0);
    vT = 0.0;
    vSeed = 0.0;
    return;
  }

  float endT = 1.0;
  if (uAssemble < 0.9999) {
    vec3 rb = evalRebeam(aUv.x, aUv.y, pWorld.y);
    endT = rb.x;
    if (rb.y <= 0.001) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      vColor = vec3(0.0);
      vT = 0.0;
      vSeed = 0.0;
      return;
    }
  }

  vec3 p0 = uSensorOrigin;
  vec3 p1 = mix(uSensorOrigin, pWorld, endT);
  vec4 c0 = uViewProj * vec4(p0, 1.0);
  vec4 c1 = uViewProj * vec4(p1, 1.0);
  float t0 = 0.0;
  float t1 = endT;

  // Analytically clip segment to the near plane so rays remain rock-solid in macro
  // and POV shots where one endpoint lies behind the viewer (avoids driver w<=0 line drops).
  const float wMin = 0.045;
  if (c0.w < wMin && c1.w < wMin) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    vColor = vec3(0.0);
    vT = 0.0;
    vSeed = 0.0;
    return;
  }
  if (c0.w < wMin) {
    float k = clamp((wMin - c0.w) / max(c1.w - c0.w, 1e-6), 0.0, 1.0);
    c0 = mix(c0, c1, k);
    t0 = mix(t0, t1, k);
  } else if (c1.w < wMin) {
    float k = clamp((wMin - c1.w) / max(c0.w - c1.w, 1e-6), 0.0, 1.0);
    c1 = mix(c1, c0, k);
    t1 = mix(t1, t0, k);
  }

  gl_Position = (aEnd < 0.5) ? c0 : c1;
  vColor = uBeamColor;
  vT = (aEnd < 0.5) ? t0 : t1;
  vSeed = aSeed.x;
}
`;

export const BEAM_RAY_FS = `${HEADER}
${COMMON_MATH}
${DIRECT_OUT_GLSL}
in vec3 vColor;
in float vT;
in float vSeed;
out vec4 fragColor;

uniform float uBeamIntensity;
uniform float uWavePhase;
uniform float uRayGain;

void main() {
  // Strictly controlled at vT=0 where rays converge at the D0 aperture,
  // brighter just outside the lens and at the landing point, whisper-fine mid-air.
  float apertureGuard = mix(0.06, 1.0, smoothstep(0.0, 0.025, vT));
  float nearGlow = exp(-vT * 5.0) * 0.022 * apertureGuard;
  float midAir = 0.0095 * smoothstep(0.0, 0.04, vT);
  float landing = smoothstep(0.78, 0.985, vT) * 0.017 * (1.0 - smoothstep(0.992, 1.0, vT) * 0.25);

  // Soft animated traveling pulse synchronized across sensors.
  float d1 = vT - uWavePhase;
  float d2 = vT - fract(uWavePhase + 0.5);
  float pulse = exp(-(d1 * d1) / 0.012) * 0.020 + exp(-(d2 * d2) / 0.012) * 0.012;
  pulse *= smoothstep(0.0, 0.06, vT);

  float var = 0.52 + 0.96 * vSeed;
  float a = (nearGlow + midAir + landing + pulse) * var * uBeamIntensity * uRayGain;
  vec3 col = mix(vColor, vec3(0.92, 0.97, 1.0), clamp(pulse * 12.0 + landing * 8.0, 0.0, 0.32));
  fragColor = vec4(encodeAdditiveColor(col * a), sanitizeScalar(a, 1.0));
}
`;

// ---------------------------------------------------------------------------
// 6. Curved volumetric FOV beam cone (Layer 3)
// ---------------------------------------------------------------------------
export const CONE_VS = `${HEADER}
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aParams; // tAlong, edgeFade

uniform mat4 uViewProj;

out vec3 vWorldPos;
out vec3 vNormal;
out vec2 vParams;

void main() {
  vWorldPos = aPos;
  vNormal = aNormal;
  vParams = aParams;
  gl_Position = uViewProj * vec4(aPos, 1.0);
}
`;

export const CONE_FS = `${HEADER}
${COMMON_MATH}
${DIRECT_OUT_GLSL}
in vec3 vWorldPos;
in vec3 vNormal;
in vec2 vParams;
out vec4 fragColor;

uniform vec3 uCamPos;
uniform vec3 uColor;
uniform float uIntensity;
uniform float uWavePhase;

void main() {
  if (vWorldPos.y < 0.0) discard;

  float tAlong = clamp(vParams.x, 0.0, 1.0);
  float edgeFade = clamp(vParams.y, 0.0, 1.0);

  vec3 toCam = uCamPos - vWorldPos;
  float camDist = length(toCam);
  vec3 V = (camDist > 1e-5) ? (toCam / camDist) : vec3(0.0, 0.0, 1.0);
  vec3 N = safeNormalize(vNormal, vec3(0.0, 1.0, 0.0));
  float ndv = clamp(abs(dot(N, V)), 0.0, 1.0);

  // Softly fade grazing silhouette edges, floor contact, and close-up camera entry.
  float viewFade = smoothstep(0.0, 0.52, ndv);
  float floorFade = smoothstep(0.0, 0.16, vWorldPos.y);
  float nearCamFade = smoothstep(0.28, 0.95, camDist);
  float along = smoothstep(0.0, 0.035, tAlong) * pow(max(1.0 - tAlong, 1e-6), 2.7);

  float dw = tAlong - uWavePhase * 0.85;
  float wave = 1.0 + 0.32 * exp(-(dw * dw) / 0.018);

  float a = along * viewFade * floorFade * nearCamFade * (0.45 + 0.55 * edgeFade) * wave * uIntensity;
  fragColor = vec4(encodeAdditiveColor(uColor * a), sanitizeScalar(a, 1.0));
}
`;

// ---------------------------------------------------------------------------
// 7. Translucent lines (curved FOV frustum wireframe and skeleton bones)
// ---------------------------------------------------------------------------
export const LINE_VS = `${HEADER}
layout(location = 0) in vec4 aPosAlpha;

uniform mat4 uViewProj;

out vec3 vWorldPos;
out float vAlpha;

void main() {
  vWorldPos = aPosAlpha.xyz;
  vAlpha = aPosAlpha.w;
  gl_Position = uViewProj * vec4(aPosAlpha.xyz, 1.0);
}
`;

export const LINE_FS = `${HEADER}
${COMMON_MATH}
${DIRECT_OUT_GLSL}
in vec3 vWorldPos;
in float vAlpha;
out vec4 fragColor;

uniform vec3 uColor;
uniform float uOpacity;
uniform float uClipFloor;
uniform vec3 uFadeOrigin;
uniform vec2 uFadeRange; // (near, far); disabled when y <= x

void main() {
  if (uClipFloor > 0.5 && vWorldPos.y < -0.002) discard;
  float distFade = 1.0;
  if (uFadeRange.y > uFadeRange.x) {
    float d = length(vWorldPos - uFadeOrigin);
    distFade = mix(1.0, 0.28, smoothstep(uFadeRange.x, uFadeRange.y, d));
  }
  float a = sanitizeScalar(vAlpha * uOpacity * distFade, 1.0);
  fragColor = vec4(encodeSceneColor(uColor), a);
}
`;

// ---------------------------------------------------------------------------
// 8. Optional ToF Floor Cloud (unprojected via uXyTable, real occlusion shadows)
// ---------------------------------------------------------------------------
export const FLOOR_CLOUD_VS = `${HEADER}
${COMMON_MATH}

layout(location = 0) in vec2 aUv;   // u, v (uint16)
layout(location = 1) in float aZMm; // zMm (uint16)
layout(location = 2) in float aIr;  // normalized [0..1]
layout(location = 3) in float aVis; // 0=occluded, 1=visible

uniform sampler2D uXyTable;
uniform ivec2 uTexSize;
uniform vec2 uPrincipal;
uniform vec2 uFocal;
uniform float uPinhole;
uniform mat3 uR_d2w;
uniform vec3 uT_d2w;
uniform mat4 uViewProj;
uniform vec3 uCamPos;
uniform vec3 uColor;
uniform float uProjScale;
uniform float uDpr;
uniform float uPointSize;

out vec3 vColor;
out float vAlpha;

void main() {
  if (aVis < 0.5) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    vColor = vec3(0.0);
    vAlpha = 0.0;
    return;
  }
  ivec2 iuv = clamp(ivec2(int(aUv.x + 0.5), int(aUv.y + 0.5)), ivec2(0), max(uTexSize - ivec2(1), ivec2(0)));
  vec2 lut = texelFetch(uXyTable, iuv, 0).rg;
  if (isnan(lut.x) || isnan(lut.y) || abs(lut.x) > 1e6 || abs(lut.y) > 1e6) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    vColor = vec3(0.0);
    vAlpha = 0.0;
    return;
  }
  vec2 xy = (uPinhole > 0.5) ? ((aUv - uPrincipal) / max(uFocal, vec2(1.0))) : lut;
  float z = aZMm * 0.001;
  vec3 pWorld = uR_d2w * vec3(xy * z, z) + uT_d2w;
  // Lift slightly off y=0 basalt to avoid z-fighting; clamp when pinhole warps downward.
  pWorld.y = max(pWorld.y + 0.004, 0.003);

  vec4 clip = uViewProj * vec4(pWorld, 1.0);
  if (clip.w <= 0.03) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    vColor = vec3(0.0);
    vAlpha = 0.0;
    return;
  }
  gl_Position = clip;

  float r = length(pWorld.xz);
  float edgeFade = 1.0 - smoothstep(1.66, 1.96, r);
  float ir = clamp(aIr, 0.18, 1.0);
  // Gently compensate 1/z^2 grazing spacing while keeping multi-sensor additive overlap below
  // the AgX highlight shoulder so missing-sensor ToF occlusion shadows read crisply.
  float zBoost = mix(0.68, 1.06, clamp((z - 1.6) / 1.9, 0.0, 1.0));
  // Attenuate at grazing view angles where foreshortening stacks many floor dots per pixel.
  vec3 toCam = uCamPos - pWorld;
  float viewSin = clamp(abs(toCam.y) / max(length(toCam), 0.1), 0.0, 1.0);
  float grazeAtt = mix(0.20, 1.0, smoothstep(0.08, 0.72, viewSin));
  vColor = sanitizeHdr(uColor * (0.36 + 0.54 * ir) * zBoost);
  vAlpha = sanitizeScalar((0.16 + 0.22 * ir) * edgeFade * grazeAtt, 0.65);

  float px = (0.0105 * uProjScale / max(clip.w, 0.3) + 0.65 * uDpr) * clamp(uPointSize, 0.65, 1.6);
  gl_PointSize = clamp(px, 1.65 * uDpr, 6.5 * uDpr);
}
`;

export const FLOOR_CLOUD_FS = `${HEADER}
${COMMON_MATH}
${DIRECT_OUT_GLSL}
in vec3 vColor;
in float vAlpha;
out vec4 fragColor;

void main() {
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(c, c);
  if (r2 > 1.0) discard;
  float w = (1.0 - smoothstep(0.35, 1.0, r2)) * vAlpha;
  fragColor = vec4(encodeAdditiveColor(vColor * w), sanitizeScalar(w, 1.0));
}
`;

// ---------------------------------------------------------------------------
// 9. Optical sprites (dust motes, D0 lens-flare glints, skeleton joints)
// ---------------------------------------------------------------------------
export const SPRITE_VS = `${HEADER}
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;
layout(location = 2) in vec3 aParams; // x=sizePx, y=alpha, z=kind (0=dust, 1=lensGlint, 2=joint)

uniform mat4 uViewProj;

out vec3 vColor;
out vec2 vParams;

void main() {
  vec4 clip = uViewProj * vec4(aPos, 1.0);
  if (clip.w <= 0.03 || aParams.y <= 0.0005 || aParams.x <= 0.1) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    vColor = vec3(0.0);
    vParams = vec2(0.0);
    return;
  }
  gl_Position = clip;
  gl_PointSize = aParams.x;
  vColor = aColor;
  vParams = aParams.yz;
}
`;

export const SPRITE_FS = `${HEADER}
${COMMON_MATH}
${DIRECT_OUT_GLSL}
in vec3 vColor;
in vec2 vParams; // x=alpha, y=kind
out vec4 fragColor;

void main() {
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(c, c);
  if (r2 > 1.0) discard;
  float alpha = vParams.x;
  int kind = int(vParams.y + 0.5);

  if (kind == 0) {
    // Faint floating dust mote (additive).
    float g = exp(-r2 * 4.5) * (1.0 - r2);
    fragColor = vec4(encodeAdditiveColor(vColor * (g * alpha)), sanitizeScalar(g * alpha, 1.0));
  } else if (kind == 1) {
    // Crisp optical ToF lens glint: tight hot core + soft halo + delicate 4-point flare (additive).
    float core = exp(-r2 * 32.0);
    float halo = exp(-r2 * 5.2) * (1.0 - r2) * 0.42;
    float streakH = exp(-abs(c.y) * 26.0) * exp(-abs(c.x) * 3.8) * 0.28;
    float streakV = exp(-abs(c.x) * 28.0) * exp(-abs(c.y) * 4.8) * 0.16;
    float env = (1.0 - r2);
    vec3 col = mix(vColor, vec3(1.0), 0.72) * core +
               vColor * (halo + (streakH + streakV) * env);
    fragColor = vec4(encodeAdditiveColor(col * alpha), sanitizeScalar(alpha, 1.0));
  } else {
    // Skeleton joint (alpha-over): bright HDR core + crisp ring over a subtle dark outer rim
    // so joints remain legible across all 5 color modes (including bright RGB/IR).
    float r = sqrt(max(r2, 0.0));
    float darkDisc = 1.0 - smoothstep(0.74, 0.98, r);
    float core = 1.0 - smoothstep(0.22, 0.48, r);
    float dr = (r - 0.62) / 0.10;
    float ring = exp(-(dr * dr)) * 0.85;
    float bright = clamp(core + ring, 0.0, 1.0);
    vec3 darkCol = vec3(0.008, 0.012, 0.020);
    vec3 litCol = mix(vColor * 1.9, vec3(2.6, 2.85, 3.1), core * 0.82);
    vec3 col = mix(darkCol, litCol, bright);
    float w = clamp(max(darkDisc * 0.78, bright), 0.0, 1.0) * alpha;
    fragColor = vec4(encodeSceneColor(col), sanitizeScalar(w, 1.0));
  }
}
`;

// ---------------------------------------------------------------------------
// 10. Post-processing (Bloom prefilter, separable Gaussian blur, AgX composite)
// ---------------------------------------------------------------------------
export const BLOOM_PREFILTER_FS = `${HEADER}
${COMMON_MATH}
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uSource;
uniform vec2 uTexelSize; // 1 / sourceSize
uniform float uThreshold;
uniform float uKnee;

float luma(vec3 c) {
  return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

void main() {
  // 4-tap bilinear downsample with Karis weighting to suppress 1-px fireflies.
  vec2 o = uTexelSize * 0.75;
  vec3 c0 = sanitizeHdr(texture(uSource, vUv + vec2(-o.x, -o.y)).rgb);
  vec3 c1 = sanitizeHdr(texture(uSource, vUv + vec2( o.x, -o.y)).rgb);
  vec3 c2 = sanitizeHdr(texture(uSource, vUv + vec2(-o.x,  o.y)).rgb);
  vec3 c3 = sanitizeHdr(texture(uSource, vUv + vec2( o.x,  o.y)).rgb);

  float w0 = 1.0 / (1.0 + luma(c0) * 0.35);
  float w1 = 1.0 / (1.0 + luma(c1) * 0.35);
  float w2 = 1.0 / (1.0 + luma(c2) * 0.35);
  float w3 = 1.0 / (1.0 + luma(c3) * 0.35);
  vec3 c = (c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3) / max(w0 + w1 + w2 + w3, 1e-5);

  // Soft-knee bright-pass extraction.
  float br = max(c.r, max(c.g, c.b));
  float knee = max(uKnee, 1e-4);
  float rq = clamp(br - uThreshold + knee, 0.0, 2.0 * knee);
  rq = (rq * rq) / (4.0 * knee);
  float contrib = max(rq, br - uThreshold) / max(br, 1e-5);
  fragColor = vec4(sanitizeHdr(c * contrib), 1.0);
}
`;

export const BLOOM_BLUR_FS = `${HEADER}
${COMMON_MATH}
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uSource;
uniform vec2 uStep; // (1/w, 0) or (0, 1/h) scaled by radius

void main() {
  // 9-tap Gaussian using 5 bilinear-filtered taps.
  vec3 acc = sanitizeHdr(texture(uSource, vUv).rgb) * 0.227027027;
  acc += sanitizeHdr(texture(uSource, vUv + uStep * 1.38461538).rgb) * 0.316216216;
  acc += sanitizeHdr(texture(uSource, vUv - uStep * 1.38461538).rgb) * 0.316216216;
  acc += sanitizeHdr(texture(uSource, vUv + uStep * 3.23076923).rgb) * 0.070270270;
  acc += sanitizeHdr(texture(uSource, vUv - uStep * 3.23076923).rgb) * 0.070270270;
  fragColor = vec4(sanitizeHdr(acc), 1.0);
}
`;

export const COMPOSITE_FS = `${HEADER}
${COMMON_MATH}
${AGX_GLSL}
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uScene;
uniform sampler2D uBloom0;
uniform sampler2D uBloom1;
uniform sampler2D uBloom2;
uniform float uBloomStrength;
uniform float uExposure;
uniform float uVignette; // 1.0 = default studio vignette, 0.0 = off

void main() {
  vec3 scene = sanitizeHdr(texture(uScene, vUv).rgb);
  vec3 b0 = sanitizeHdr(texture(uBloom0, vUv).rgb);
  vec3 b1 = sanitizeHdr(texture(uBloom1, vUv).rgb);
  vec3 b2 = sanitizeHdr(texture(uBloom2, vUv).rgb);
  vec3 bloom = b0 * 0.46 + b1 * 0.36 + b2 * 0.28;

  vec3 hdr = sanitizeHdr((scene + bloom * uBloomStrength) * uExposure);
  vec3 lin = agxToneMap(hdr);

  // Subtle optical vignette keeping focus on the center stage.
  vec2 centered = (vUv - 0.5) * 1.4142;
  float vig = 1.0 - 0.16 * clamp(uVignette, 0.0, 2.0) * smoothstep(0.45, 1.18, length(centered));
  lin *= vig;

  vec3 srgb = linearToSrgb(lin);

  // 1-LSB Interleaved Gradient Noise dither to eliminate dark-gradient banding.
  float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
  srgb = clamp(srgb + (ign - 0.5) / 255.0, vec3(0.0), vec3(1.0));

  fragColor = vec4(srgb, 1.0);
}
`;
