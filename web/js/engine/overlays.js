// Self-contained pure WebGL2 3D overlay renderer:
//   1. Skeletons (K4AS demo + live COCO-17 per-sensor & fused, with dead-reckoning,
//      fused-first auto-hide, stale fade, and camera-facing billboarded bone ribbons).
//   2. Calibration ball lock markers (Fresnel translucent sphere at exact radiusM +
//      crisp equatorial/meridian wireframe rings; sensor tint / emerald still / gold cap).
//   3. XR space gizmos (local + remote peers: play-area polygon/2x2 m rect on y = 0.004,
//      front -Z tick, origin cross, headset box + visor, controller spheres, highlight
//      state, and X1 alignment breadcrumb spheres with tether lines).
//   4. Gravity-down vectors (subtle arrow + base tick from sensor origin).
//
// Supports linear HDR (desktop) and direct AgX+sRGB output (WebXR via ctx.directOutput).

import {
  clamp,
  m4FromQuatTranslation,
  m4FromYawXZ,
  m4TransformDir,
  m4TransformPoint,
  v3Cross,
  v3IsFinite,
  v3Len,
  v3Norm,
  v3Sub,
} from './math3d.js';
import { getSensorStyle, srgbToLin3 } from './palette.js';
import { buildTargetAPoseJoints } from './avatar_capture_guide.js';
import {
  createDynamicBuffer,
  createProgram,
  deleteDynamicBuffer,
  restoreDefaultDrawState,
  uploadDynamicBuffer,
} from './gl_utils.js';
import {
  COMMON_MATH,
  DIRECT_OUT_GLSL,
  HEADER,
  bindDirectOutputUniforms,
} from './shader_common.js';

export const FUSED_ACTIVE_MS = 1500;
export const SKELETON_STALE_MS = 1500;
export const SKELETON_FADE_START_MS = 700;
export const CALIB_BALL_STALE_MS = 1000;
export const CALIB_BALL_FADE_START_MS = 500;
export const REMOTE_XR_TIMEOUT_MS = 5000;
export const REMOTE_XR_FADE_START_MS = 4000;

const JOINT_PERSIST_MS = 300;
const JOINT_DECAY_TAU_S = 0.07;
const JOINT_MAX_SPEED = 3.0;
const JOINT_APPROACH_RATE = 18.0;
const MAX_JOINTS_PER_TRACK = 32;
const FLOOR_GIZMO_Y = 0.004;
const TWO_PI = Math.PI * 2;

// Standard COCO-17 bone pairs:
// 0 nose, 1/2 L/R eye, 3/4 L/R ear, 5/6 L/R shoulder, 7/8 L/R elbow,
// 9/10 L/R wrist, 11/12 L/R hip, 13/14 L/R knee, 15/16 L/R ankle.
export const COCO17_BONES = [
  [0, 1], [0, 2], [1, 3], [2, 4],
  [5, 6], [5, 11], [6, 12], [11, 12],
  [5, 7], [7, 9], [6, 8], [8, 10],
  [11, 13], [13, 15], [12, 14], [14, 16],
];

const DEFAULT_XR_BOUNDS = [
  [-1, -1],
  [1, -1],
  [1, 1],
  [-1, 1],
];

const LIN_STILL = srgbToLin3([0.20, 1.0, 0.533]);     // #33ff88 emerald
const LIN_CAP = srgbToLin3([1.0, 0.831, 0.369]);      // #ffd45e luminous gold
const LIN_XR_IDLE = srgbToLin3([0.40, 0.80, 1.0]);    // #66ccff
const LIN_XR_READY = srgbToLin3([0.20, 1.0, 0.533]);  // #33ff88
const LIN_XR_REVISIT = srgbToLin3([1.0, 0.80, 0.20]); // #ffcc33
const LIN_XR_REJECT = srgbToLin3([1.0, 0.267, 0.267]);// #ff4444
const LIN_XR_GRAB = srgbToLin3([0.40, 0.867, 1.0]);   // #66ddff
const LIN_XR_REMOTE = srgbToLin3([1.0, 0.667, 0.333]);// #ffaa55
const LIN_CRUMB_XR = srgbToLin3([0.298, 0.878, 1.0]); // #4ce0ff
const LIN_CRUMB_SKEL = srgbToLin3([0.20, 1.0, 0.533]);// #33ff88
const LIN_CRUMB_CENT = srgbToLin3([1.0, 0.667, 0.20]);// #ffaa33
const LIN_VISOR = [0.008, 0.010, 0.015];
const LIN_BONE_BACK = [0.008, 0.012, 0.020];
const LIN_DEMO_BONE = [2.1, 2.35, 2.65];
const LIN_DEMO_JOINT = [0.62, 0.94, 1.0];
const LIN_FUSED_BONE = [2.2, 2.3, 2.45];
const LIN_FUSED_JOINT = [0.92, 0.96, 1.0];
const DEFAULT_GRAVITY_SRGB = [0.62, 0.84, 1.0];

// --- GLSL ES 3.00 shaders (<= 4 varyings each, no fixed-size array params) ---

const COLOR_VS = `${HEADER}
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aColor;

uniform mat4 uViewProj;

out vec4 vColor;

void main() {
  vColor = aColor;
  gl_Position = uViewProj * vec4(aPos, 1.0);
}
`;

const COLOR_FS = `${HEADER}
${COMMON_MATH}
${DIRECT_OUT_GLSL}

in vec4 vColor;
out vec4 fragColor;

void main() {
  float a = sanitizeScalar(vColor.a, 1.0);
  if (a <= 0.001) discard;
  fragColor = vec4(encodeSceneColor(vColor.rgb), a);
}
`;

const SPHERE_VS = `${HEADER}
layout(location = 0) in vec3 aUnitPos;
layout(location = 1) in vec4 aCenterRadius;
layout(location = 2) in vec4 aColorAlpha;
layout(location = 3) in vec2 aRim;

uniform mat4 uViewProj;

out vec3 vWorldPos;
out vec3 vNormal;
out vec4 vColorAlpha;
out vec2 vRim;

void main() {
  vec3 wp = aCenterRadius.xyz + aUnitPos * aCenterRadius.w;
  vWorldPos = wp;
  vNormal = aUnitPos;
  vColorAlpha = aColorAlpha;
  vRim = aRim;
  gl_Position = uViewProj * vec4(wp, 1.0);
}
`;

const SPHERE_FS = `${HEADER}
${COMMON_MATH}
${DIRECT_OUT_GLSL}

uniform vec3 uCamPos;

in vec3 vWorldPos;
in vec3 vNormal;
in vec4 vColorAlpha;
in vec2 vRim;
out vec4 fragColor;

void main() {
  vec3 n = safeNormalize(vNormal, vec3(0.0, 1.0, 0.0));
  vec3 v = safeNormalize(uCamPos - vWorldPos, vec3(0.0, 0.0, 1.0));
  float ndotv = clamp(abs(dot(n, v)), 0.0, 1.0);
  float rimPow = max(vRim.y, 0.5);
  float fres = pow(max(1.0 - ndotv, 1e-6), rimPow);
  vec3 keyDir = vec3(0.348, 0.846, 0.404);
  float key = 0.68 + 0.32 * clamp(dot(n, keyDir), 0.0, 1.0);
  vec3 col = vColorAlpha.rgb * (key + fres * 1.15);
  float a = sanitizeScalar(mix(vColorAlpha.a, vRim.x, fres), 1.0);
  if (a <= 0.001) discard;
  fragColor = vec4(encodeSceneColor(col), a);
}
`;

const JOINT_VS = `${HEADER}
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;
layout(location = 2) in vec2 aParams; // x = sizePx, y = alpha

uniform mat4 uViewProj;

out vec3 vColor;
out float vAlpha;

void main() {
  vec4 clip = uViewProj * vec4(aPos, 1.0);
  if (clip.w <= 0.03 || aParams.y <= 0.001 || aParams.x <= 0.5) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 1.0;
    vColor = vec3(0.0);
    vAlpha = 0.0;
    return;
  }
  gl_Position = clip;
  gl_PointSize = aParams.x;
  vColor = aColor;
  vAlpha = aParams.y;
}
`;

const JOINT_FS = `${HEADER}
${COMMON_MATH}
${DIRECT_OUT_GLSL}

in vec3 vColor;
in float vAlpha;
out vec4 fragColor;

void main() {
  if (vAlpha <= 0.001) discard;
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(c, c);
  if (r2 > 1.0) discard;
  float r = sqrt(max(r2, 0.0));
  float darkDisc = 1.0 - smoothstep(0.74, 0.98, r);
  float core = 1.0 - smoothstep(0.22, 0.48, r);
  float dr = (r - 0.62) / 0.10;
  float ring = exp(-(dr * dr)) * 0.85;
  float bright = clamp(core + ring, 0.0, 1.0);
  vec3 darkCol = vec3(0.008, 0.012, 0.020);
  vec3 litCol = mix(vColor * 1.9, vec3(2.6, 2.85, 3.1), core * 0.78);
  vec3 col = mix(darkCol, litCol, bright);
  float w = sanitizeScalar(clamp(max(darkDisc * 0.78, bright), 0.0, 1.0) * vAlpha, 1.0);
  if (w <= 0.001) discard;
  fragColor = vec4(encodeSceneColor(col), w);
}
`;

function defaultNowMs() {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

function fadeFactor(ageMs, fadeStartMs, staleMs) {
  if (ageMs < 0) return 1;
  if (ageMs >= staleMs) return 0;
  if (ageMs <= fadeStartMs) return 1;
  return 1 - (ageMs - fadeStartMs) / Math.max(1, staleMs - fadeStartMs);
}

function readVec3(p) {
  if (!p) return null;
  if (Array.isArray(p) || ArrayBuffer.isView(p)) {
    return p.length >= 3 && v3IsFinite(p) ? [p[0], p[1], p[2]] : null;
  }
  if (Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z)) {
    return [p.x, p.y, p.z];
  }
  return null;
}

function readPose(obj) {
  if (!obj) return null;
  if (Array.isArray(obj) || ArrayBuffer.isView(obj)) {
    const p = readVec3(obj);
    return p ? { p, q: null } : null;
  }
  const p = readVec3(obj.p || obj.pos || obj.position);
  if (!p) return null;
  const qRaw = obj.q || obj.quat || obj.orientation;
  let q = null;
  if (qRaw && (Array.isArray(qRaw) || ArrayBuffer.isView(qRaw)) && qRaw.length >= 4) {
    if (Number.isFinite(qRaw[0]) && Number.isFinite(qRaw[1]) && Number.isFinite(qRaw[2]) && Number.isFinite(qRaw[3])) {
      q = [qRaw[0], qRaw[1], qRaw[2], qRaw[3]];
    }
  } else if (qRaw && Number.isFinite(qRaw.x) && Number.isFinite(qRaw.y) && Number.isFinite(qRaw.z) && Number.isFinite(qRaw.w)) {
    q = [qRaw.x, qRaw.y, qRaw.z, qRaw.w];
  }
  return { p, q };
}

function buildUnitSphere(lonSegs = 24, latSegs = 16) {
  const verts = [];
  const indices = [];
  for (let iy = 0; iy <= latSegs; iy++) {
    const phi = (iy / latSegs) * Math.PI;
    const sp = Math.sin(phi);
    const cp = Math.cos(phi);
    for (let ix = 0; ix <= lonSegs; ix++) {
      const theta = (ix / lonSegs) * TWO_PI;
      verts.push(sp * Math.cos(theta), cp, sp * Math.sin(theta));
    }
  }
  const row = lonSegs + 1;
  for (let iy = 0; iy < latSegs; iy++) {
    for (let ix = 0; ix < lonSegs; ix++) {
      const a = iy * row + ix;
      const b = a + 1;
      const c = (iy + 1) * row + ix + 1;
      const d = (iy + 1) * row + ix;
      // CCW outward: (b - a) x (d - a) = dP/dtheta x dP/dphi = +P.
      if (iy > 0) indices.push(a, b, c);
      if (iy < latSegs - 1) indices.push(a, c, d);
    }
  }
  return {
    vertices: new Float32Array(verts),
    indices: new Uint16Array(indices),
  };
}

function highlightColor(highlight) {
  switch (highlight) {
    case 'ready':
      return [LIN_XR_READY[0] * 1.55, LIN_XR_READY[1] * 1.55, LIN_XR_READY[2] * 1.55];
    case 'revisit':
      return [LIN_XR_REVISIT[0] * 1.45, LIN_XR_REVISIT[1] * 1.45, LIN_XR_REVISIT[2] * 1.45];
    case 'reject':
      return [LIN_XR_REJECT[0] * 1.65, LIN_XR_REJECT[1] * 1.65, LIN_XR_REJECT[2] * 1.65];
    case 'grab':
      return [LIN_XR_GRAB[0] * 1.75, LIN_XR_GRAB[1] * 1.75, LIN_XR_GRAB[2] * 1.75];
    default:
      return [LIN_XR_IDLE[0] * 1.1, LIN_XR_IDLE[1] * 1.1, LIN_XR_IDLE[2] * 1.1];
  }
}

function createSkeletonTrack() {
  return {
    lastUpdate: -Infinity,
    lastTick: null,
    dirty: false,
    current: new Map(), // jointId (number) -> { x, y, z, vx, vy, vz, conf, t }
    rendered: new Map(), // jointId (number) -> { x, y, z, conf }
  };
}

function updateSkeletonTrack(track, jointsMap, nowMs) {
  const prev = track.current;
  const dt = Number.isFinite(track.lastUpdate) ? (nowMs - track.lastUpdate) / 1000 : 0;
  const next = new Map();
  let freshCount = 0;
  if (jointsMap && typeof jointsMap === 'object') {
    for (const key of Object.keys(jointsMap)) {
      if (next.size >= MAX_JOINTS_PER_TRACK) break;
      const jid = Number(key);
      if (!Number.isInteger(jid) || jid < 0) continue;
      const j = jointsMap[key];
      if (!j || j.length < 3) continue;
      const x = j[0], y = j[1], z = j[2];
      const conf = j.length >= 4 && Number.isFinite(j[3]) ? j[3] : 1.0;
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z) || conf <= 0) continue;
      const p = prev.get(jid);
      const usable = p && dt > 1e-3 && dt < 0.5;
      let vx = usable ? (x - p.x) / dt : 0;
      let vy = usable ? (y - p.y) / dt : 0;
      let vz = usable ? (z - p.z) / dt : 0;
      const speed = Math.hypot(vx, vy, vz);
      if (speed > JOINT_MAX_SPEED) {
        const s = JOINT_MAX_SPEED / speed;
        vx *= s;
        vy *= s;
        vz *= s;
      }
      next.set(jid, { x, y, z, vx, vy, vz, conf, t: nowMs });
      freshCount++;
    }
  }

  // Keep briefly dropped joints frozen to avoid single-frame blinking.
  for (const [jid, p] of prev) {
    if (next.size >= MAX_JOINTS_PER_TRACK) break;
    if (!next.has(jid) && nowMs - p.t < JOINT_PERSIST_MS) {
      next.set(jid, { x: p.x, y: p.y, z: p.z, vx: 0, vy: 0, vz: 0, conf: p.conf, t: p.t });
    }
  }

  track.current = next;
  track.dirty = true;
  if (freshCount > 0) {
    track.lastUpdate = nowMs;
  }
}

function sampleSkeletonTrack(track, nowMs) {
  if (!track || track.current.size === 0 || !Number.isFinite(track.lastUpdate)) return null;
  const age = nowMs - track.lastUpdate;
  const alpha = fadeFactor(age, SKELETON_FADE_START_MS, SKELETON_STALE_MS);
  if (alpha <= 0) {
    track.rendered.clear();
    return null;
  }

  // Avoid advancing smoothing twice on stereo left/right passes at the same nowMs.
  if (track.dirty || track.lastTick !== nowMs) {
    const frameDt = track.lastTick === null
      ? 0.016
      : clamp((nowMs - track.lastTick) / 1000, 0, 0.1);
    track.lastTick = nowMs;
    track.dirty = false;
    const ageS = Math.max(0, age) / 1000;
    const tEff = JOINT_DECAY_TAU_S * (1 - Math.exp(-ageS / JOINT_DECAY_TAU_S));
    const k = 1 - Math.exp(-JOINT_APPROACH_RATE * frameDt);

    for (const [jid, j] of track.current) {
      const tx = j.x + j.vx * tEff;
      const ty = j.y + j.vy * tEff;
      const tz = j.z + j.vz * tEff;
      let r = track.rendered.get(jid);
      if (!r) {
        r = { x: tx, y: ty, z: tz, conf: j.conf };
        track.rendered.set(jid, r);
      } else {
        r.x += (tx - r.x) * k;
        r.y += (ty - r.y) * k;
        r.z += (tz - r.z) * k;
        r.conf = j.conf;
      }
    }
    for (const jid of track.rendered.keys()) {
      if (!track.current.has(jid)) track.rendered.delete(jid);
    }
  }

  return { joints: track.rendered, alpha };
}

// Growable Float32 scratch array to avoid per-frame GC spikes.
class FloatScratch {
  constructor(initial = 1024) {
    this.data = new Float32Array(initial);
    this.len = 0;
  }

  reset() {
    this.len = 0;
  }

  ensure(extra) {
    const need = this.len + extra;
    if (need <= this.data.length) return;
    let cap = this.data.length;
    while (cap < need) cap *= 2;
    const next = new Float32Array(cap);
    next.set(this.data.subarray(0, this.len));
    this.data = next;
  }

  push7(x, y, z, r, g, b, a) {
    this.ensure(7);
    const d = this.data;
    const o = this.len;
    d[o] = x; d[o + 1] = y; d[o + 2] = z;
    d[o + 3] = r; d[o + 4] = g; d[o + 5] = b; d[o + 6] = a;
    this.len = o + 7;
  }

  push8(x, y, z, r, g, b, s, a) {
    this.ensure(8);
    const d = this.data;
    const o = this.len;
    d[o] = x; d[o + 1] = y; d[o + 2] = z;
    d[o + 3] = r; d[o + 4] = g; d[o + 5] = b;
    d[o + 6] = s; d[o + 7] = a;
    this.len = o + 8;
  }

  push10(cx, cy, cz, rad, r, g, b, fillA, rimA, rimPow) {
    this.ensure(10);
    const d = this.data;
    const o = this.len;
    d[o] = cx; d[o + 1] = cy; d[o + 2] = cz; d[o + 3] = rad;
    d[o + 4] = r; d[o + 5] = g; d[o + 6] = b; d[o + 7] = fillA;
    d[o + 8] = rimA; d[o + 9] = rimPow;
    this.len = o + 10;
  }

  view() {
    return this.data.subarray(0, this.len);
  }
}

function pushLine(buf, a, b, colA, alphaA, colB = colA, alphaB = alphaA) {
  buf.push7(a[0], a[1], a[2], colA[0], colA[1], colA[2], alphaA);
  buf.push7(b[0], b[1], b[2], colB[0], colB[1], colB[2], alphaB);
}

function pushQuad(buf, p0, p1, p2, p3, r, g, b, a) {
  buf.push7(p0[0], p0[1], p0[2], r, g, b, a);
  buf.push7(p1[0], p1[1], p1[2], r, g, b, a);
  buf.push7(p2[0], p2[1], p2[2], r, g, b, a);
  buf.push7(p0[0], p0[1], p0[2], r, g, b, a);
  buf.push7(p2[0], p2[1], p2[2], r, g, b, a);
  buf.push7(p3[0], p3[1], p3[2], r, g, b, a);
}

function pushCircle(buf, center, axisU, axisV, radius, segs, col, alpha) {
  let px = center[0] + axisU[0] * radius;
  let py = center[1] + axisU[1] * radius;
  let pz = center[2] + axisU[2] * radius;
  for (let i = 1; i <= segs; i++) {
    const a = (i / segs) * TWO_PI;
    const ca = Math.cos(a) * radius;
    const sa = Math.sin(a) * radius;
    const nx = center[0] + axisU[0] * ca + axisV[0] * sa;
    const ny = center[1] + axisU[1] * ca + axisV[1] * sa;
    const nz = center[2] + axisU[2] * ca + axisV[2] * sa;
    buf.push7(px, py, pz, col[0], col[1], col[2], alpha);
    buf.push7(nx, ny, nz, col[0], col[1], col[2], alpha);
    px = nx; py = ny; pz = nz;
  }
}

function pushOrientedBox(triBuf, lineBuf, mat, localCenter, size, col, alpha, edgeAlpha = 0) {
  const hx = size[0] * 0.5;
  const hy = size[1] * 0.5;
  const hz = size[2] * 0.5;
  const cx = localCenter[0], cy = localCenter[1], cz = localCenter[2];
  const pt = (sx, sy, sz) => m4TransformPoint(mat, [cx + sx * hx, cy + sy * hy, cz + sz * hz]);
  const c = [
    pt(-1, -1, -1), pt(1, -1, -1), pt(1, 1, -1), pt(-1, 1, -1),
    pt(-1, -1, 1), pt(1, -1, 1), pt(1, 1, 1), pt(-1, 1, 1),
  ];
  // CCW outward faces with subtle directional shading so the headset reads in 3D.
  const faces = [
    [4, 5, 6, 7, 0.85], // +Z back
    [1, 0, 3, 2, 0.95], // -Z front
    [3, 7, 6, 2, 1.15], // +Y top
    [0, 1, 5, 4, 0.58], // -Y bottom
    [5, 1, 2, 6, 0.78], // +X right
    [0, 4, 7, 3, 0.78], // -X left
  ];
  for (let i = 0; i < faces.length; i++) {
    const [i0, i1, i2, i3, shade] = faces[i];
    pushQuad(triBuf, c[i0], c[i1], c[i2], c[i3], col[0] * shade, col[1] * shade, col[2] * shade, alpha);
  }
  if (lineBuf && edgeAlpha > 0.001) {
    const edges = [
      [0, 1], [1, 2], [2, 3], [3, 0],
      [4, 5], [5, 6], [6, 7], [7, 4],
      [0, 4], [1, 5], [2, 6], [3, 7],
    ];
    const ec = [col[0] * 1.4, col[1] * 1.4, col[2] * 1.4];
    for (let i = 0; i < edges.length; i++) {
      pushLine(lineBuf, c[edges[i][0]], c[edges[i][1]], ec, edgeAlpha);
    }
  }
}

function pushBoneRibbon(backBuf, coreBuf, j0, j1, eye, projScale, dpr, coreCol, alpha, widthScale = 1.0) {
  const dir = [j1[0] - j0[0], j1[1] - j0[1], j1[2] - j0[2]];
  if (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2] < 1e-10) return;
  const mx = (j0[0] + j1[0]) * 0.5;
  const my = (j0[1] + j1[1]) * 0.5;
  const mz = (j0[2] + j1[2]) * 0.5;
  const toEye = [eye[0] - mx, eye[1] - my, eye[2] - mz];
  const dist = Math.max(v3Len(toEye), 0.25);
  const side = v3Cross(dir, toEye);
  const sl = v3Len(side);
  const sx = sl > 1e-6 ? side[0] / sl : 1;
  const sy = sl > 1e-6 ? side[1] / sl : 0;
  const sz = sl > 1e-6 ? side[2] / sl : 0;
  const mPerPx = dist / Math.max(projScale, 1);
  const hwCore = Math.max(0.0042, 1.05 * dpr * mPerPx) * widthScale;
  const hwBack = Math.max(0.0092, 2.25 * dpr * mPerPx) * widthScale;

  const emit = (buf, hw, col, a) => {
    const ox = sx * hw, oy = sy * hw, oz = sz * hw;
    pushQuad(
      buf,
      [j0[0] - ox, j0[1] - oy, j0[2] - oz],
      [j0[0] + ox, j0[1] + oy, j0[2] + oz],
      [j1[0] + ox, j1[1] + oy, j1[2] + oz],
      [j1[0] - ox, j1[1] - oy, j1[2] - oz],
      col[0], col[1], col[2], a,
    );
  };
  emit(backBuf, hwBack, LIN_BONE_BACK, 0.62 * alpha);
  emit(coreBuf, hwCore, coreCol, 0.90 * alpha);
}

function makePerpBasis(dir) {
  const ref = Math.abs(dir[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  const u = v3Norm(v3Cross(ref, dir), [1, 0, 0]);
  const v = v3Cross(dir, u);
  return { u, v };
}

export class Overlays {
  /** @param {WebGL2RenderingContext} gl */
  constructor(gl) {
    this.gl = gl;
    this._disposed = false;

    const ptRange = gl.getParameter(gl.ALIASED_POINT_SIZE_RANGE);
    this._maxPointSize = ptRange && Number.isFinite(ptRange[1]) ? ptRange[1] : 64;

    this._colorProg = createProgram(gl, 'overlay_color', COLOR_VS, COLOR_FS);
    this._sphereProg = createProgram(gl, 'overlay_sphere', SPHERE_VS, SPHERE_FS);
    this._jointProg = createProgram(gl, 'overlay_joint', JOINT_VS, JOINT_FS);

    // Dynamic color buffer (lines + triangles, stride 7 floats = 28 bytes).
    this._colorBuf = createDynamicBuffer(gl, gl.ARRAY_BUFFER);
    this._colorVao = gl.createVertexArray();
    gl.bindVertexArray(this._colorVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this._colorBuf.buf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);
    gl.bindVertexArray(null);

    // Instanced unit UV-sphere (static mesh + dynamic 10-float instance buffer).
    const sphere = buildUnitSphere(24, 16);
    this._sphereIndexCount = sphere.indices.length;
    this._sphereVbo = gl.createBuffer();
    this._sphereIbo = gl.createBuffer();
    this._sphereInstBuf = createDynamicBuffer(gl, gl.ARRAY_BUFFER);
    this._sphereVao = gl.createVertexArray();
    gl.bindVertexArray(this._sphereVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this._sphereVbo);
    gl.bufferData(gl.ARRAY_BUFFER, sphere.vertices, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this._sphereIbo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, sphere.indices, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this._sphereInstBuf.buf);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 40, 0);
    gl.vertexAttribDivisor(1, 1);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 40, 16);
    gl.vertexAttribDivisor(2, 1);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 2, gl.FLOAT, false, 40, 32);
    gl.vertexAttribDivisor(3, 1);
    gl.bindVertexArray(null);

    // Dynamic joint sprite buffer (stride 8 floats = 32 bytes).
    this._jointBuf = createDynamicBuffer(gl, gl.ARRAY_BUFFER);
    this._jointVao = gl.createVertexArray();
    gl.bindVertexArray(this._jointVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this._jointBuf.buf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 32, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 32, 12);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 32, 24);
    gl.bindVertexArray(null);

    // CPU scratch buffers.
    this._depthLines = new FloatScratch(2048);
    this._depthTris = new FloatScratch(1024);
    this._spheres = new FloatScratch(256);
    this._boneBack = new FloatScratch(1024);
    this._boneCore = new FloatScratch(1024);
    this._joints = new FloatScratch(512);
    this._colorPack = new FloatScratch(4096);
    this._prepared = {
      triOff: 0, triCount: 0,
      lineOff: 0, lineCount: 0,
      backOff: 0, backCount: 0,
      coreOff: 0, coreCount: 0,
      sphereCount: 0, jointCount: 0, total: 0,
    };

    // Overlay data state.
    this._demoSkeleton = null; // { joints, bones }
    this._fusedTrack = createSkeletonTrack();
    this._sensorTracks = new Map(); // sensorId (number) -> track
    this._rawSkeletons = new Map(); // sensorId (number) -> { joints, t } (never 'fused')
    this._calibBalls = new Map();   // sensorId (number) -> { sid, c, radius, rms, n, still, cap, t }
    this._localXr = null;
    this._remoteXr = new Map();     // sid -> { sid, head, ctl, rect, t }
    this._gravity = [];             // Array<{ origin, down, color }>
    this._avatarGuide = null;       // { active, stage, yaw, scale, progress, matched, recording }
  }

  /** Set (or clear with null) the K4AS demo skeleton in world space. */
  setDemoSkeleton(jointsWorld, bones = null) {
    if (!jointsWorld || !jointsWorld.length) {
      this._demoSkeleton = null;
      return;
    }
    this._demoSkeleton = {
      joints: jointsWorld,
      bones: Array.isArray(bones) ? bones : [],
    };
  }

  /**
   * Update a live COCO-17 skeleton in `p_cap` space.
   * `sensorOrFused` is a numeric sensor ID or `'fused'`.
   * Raw per-sensor joints are always recorded for `getRawSkeletons()` (excluding `'fused'`).
   */
  updateLiveSkeleton(sensorOrFused, jointsMap, nowMs = defaultNowMs()) {
    const t = Number.isFinite(nowMs) ? nowMs : defaultNowMs();
    if (sensorOrFused === 'fused') {
      updateSkeletonTrack(this._fusedTrack, jointsMap, t);
      return;
    }
    const sid = Number(sensorOrFused);
    if (!Number.isFinite(sid)) return;
    this._rawSkeletons.set(sid, { joints: jointsMap || {}, t });
    let track = this._sensorTracks.get(sid);
    if (!track) {
      track = createSkeletonTrack();
      this._sensorTracks.set(sid, track);
    }
    updateSkeletonTrack(track, jointsMap, t);
  }

  /** Returns `Map<number, { joints, t }>` of raw per-sensor skeletons (excludes `'fused'`). */
  getRawSkeletons() {
    return this._rawSkeletons;
  }

  clearSkeletons() {
    this._demoSkeleton = null;
    this._fusedTrack = createSkeletonTrack();
    this._sensorTracks.clear();
    this._rawSkeletons.clear();
  }

  /**
   * Update per-sensor fine-calibration ball lock markers in `p_cap` space.
   * Pass `null` to clear all markers immediately.
   */
  setCalibBalls(ballsBySensor, radiusM = 0.10, nowMs = defaultNowMs()) {
    if (!ballsBySensor || typeof ballsBySensor !== 'object') {
      this._calibBalls.clear();
      return;
    }
    const t = Number.isFinite(nowMs) ? nowMs : defaultNowMs();
    const radius = Math.max(Number.isFinite(radiusM) ? radiusM : 0.10, 0.01);
    for (const [sidKey, b] of Object.entries(ballsBySensor)) {
      if (!b || !b.c || !v3IsFinite(b.c)) continue;
      const sid = Number(sidKey);
      if (!Number.isFinite(sid)) continue;
      this._calibBalls.set(sid, {
        sid,
        c: [b.c[0], b.c[1], b.c[2]],
        radius,
        rms: b.rms ?? null,
        n: b.n ?? 0,
        still: Boolean(b.still),
        mismatch: Boolean(b.mismatch),
        cap: Boolean(b.cap),
        t,
      });
    }
  }

  /** Set the local XR space gizmo state (matches `XRController.getGizmoState()`). */
  setLocalXrGizmo(state) {
    this._localXr = state || null;
  }

  /** Update a remote peer's XR pose from the relay's `xr_pose` passthrough. */
  updateRemoteXrPose(sid, msg, nowMs = defaultNowMs()) {
    if (sid === undefined || sid === null) return;
    if (!msg || typeof msg !== 'object') {
      this._remoteXr.delete(sid);
      return;
    }
    const t = Number.isFinite(nowMs) ? nowMs : defaultNowMs();
    this._remoteXr.set(sid, {
      sid,
      head: msg.head || null,
      ctl: Array.isArray(msg.ctl) ? msg.ctl : (Array.isArray(msg.controllers) ? msg.controllers : []),
      rect: Array.isArray(msg.rect) ? msg.rect : null,
      t,
    });
  }

  /** Set world-space gravity-down arrows (`color` is sRGB [0..1]). */
  setGravityVectors(entries) {
    this._gravity = Array.isArray(entries) ? entries : [];
  }

  /** Set or clear the 3D ghost A-pose & floor ring for guided avatar capture. */
  setAvatarGuide(guide) {
    this._avatarGuide = guide && guide.active ? { ...guide } : null;
  }

  _emitAvatarGuide(ctx) {
    const g = this._avatarGuide;
    if (!g || !g.active) return;
    const eye = ctx.eye || [0, 1.5, 4];
    const projScale = ctx.projScale || 600;
    const dpr = ctx.dpr || 1;
    const yaw = Number.isFinite(g.yaw) ? g.yaw : 0;
    const scale = Number.isFinite(g.scale) ? g.scale : 1.0;
    const progress = clamp(Number.isFinite(g.progress) ? g.progress : 0, 0, 1);

    const base = g.recording
      ? (g.stage === 'recording_turn' ? LIN_CAP : LIN_STILL)
      : (g.matched ? LIN_STILL : LIN_XR_IDLE);
    const boost = g.recording ? 1.75 : (g.matched ? 1.55 : 1.25);
    const boneCol = [base[0] * boost, base[1] * boost, base[2] * boost];
    const jointCol = [base[0] * 1.4, base[1] * 1.4, base[2] * 1.4];
    const alpha = g.recording ? 0.90 : (g.matched ? 0.82 : 0.62);

    // 1. 3D ghost A-pose skeleton centered at (0, 0, 0).
    const joints = buildTargetAPoseJoints(yaw, scale);
    this._emitCocoSkeleton(joints, null, boneCol, jointCol, alpha, eye, projScale, dpr, 1.15);

    // 2. Floor guide ring (r = 0.55 m at y = 0.015 m) + forward chevron.
    const ringY = 0.015;
    const ringR = 0.55;
    const axX = [1, 0, 0];
    const axZ = [0, 0, 1];
    pushCircle(this._depthLines, [0, ringY, 0], axX, axZ, ringR, 48, boneCol, 0.45);

    const fx = Math.sin(yaw);
    const fz = Math.cos(yaw);
    const rx = Math.cos(yaw);
    const rz = -Math.sin(yaw);
    const tip = [fx * (ringR + 0.16), ringY, fz * (ringR + 0.16)];
    const wingL = [fx * (ringR + 0.03) + rx * 0.10, ringY, fz * (ringR + 0.03) + rz * 0.10];
    const wingR = [fx * (ringR + 0.03) - rx * 0.10, ringY, fz * (ringR + 0.03) - rz * 0.10];
    pushLine(this._depthLines, wingL, tip, boneCol, 0.92);
    pushLine(this._depthLines, wingR, tip, boneCol, 0.92);

    // 3. Bright floor progress arc (fills 0 -> 360 deg as hold or turn progresses).
    if (progress > 0.01) {
      const arcR = ringR + 0.045;
      const segs = Math.max(4, Math.round(progress * 48));
      const arcCol = g.recording ? [LIN_STILL[0] * 2.0, LIN_STILL[1] * 2.0, LIN_STILL[2] * 2.0] : boneCol;
      let prev = null;
      for (let i = 0; i <= segs; i++) {
        const a = yaw + (i / segs) * progress * TWO_PI;
        const pt = [Math.sin(a) * arcR, ringY + 0.004, Math.cos(a) * arcR];
        if (prev) pushLine(this._depthLines, prev, pt, arcCol, 0.95);
        prev = pt;
      }
    }
  }

  _emitHeadset(pose, col, alpha) {
    const q = pose.q || [0, 0, 0, 1];
    const mat = m4FromQuatTranslation(q, pose.p);
    // 18 x 9 x 11 cm headset body + darker front visor on local -Z.
    pushOrientedBox(this._depthTris, this._depthLines, mat, [0, 0, 0], [0.18, 0.09, 0.11], col, 0.82 * alpha, 0.88 * alpha);
    pushOrientedBox(this._depthTris, null, mat, [0, 0, -0.055], [0.16, 0.05, 0.02], LIN_VISOR, 0.95 * alpha, 0);
  }

  _emitController(pose, col, alpha) {
    this._spheres.push10(
      pose.p[0], pose.p[1], pose.p[2], 0.022,
      col[0], col[1], col[2],
      0.42 * alpha, 0.95 * alpha, 2.0,
    );
    if (pose.q) {
      const mat = m4FromQuatTranslation(pose.q, pose.p);
      const fwd = v3Norm(m4TransformDir(mat, [0, 0, -1]), [0, 0, -1]);
      const tip = [pose.p[0] + fwd[0] * 0.07, pose.p[1] + fwd[1] * 0.07, pose.p[2] + fwd[2] * 0.07];
      pushLine(this._depthLines, pose.p, tip, col, 0.85 * alpha, col, 0.2 * alpha);
    }
  }

  _emitLocalXr(ctx) {
    const st = this._localXr;
    if (!st || st.visible === false) return;
    const col = highlightColor(st.highlight);
    const off = st.offset || { x: 0, y: 0, z: 0, yaw: 0 };
    const rig = m4FromYawXZ(
      Number.isFinite(off.yaw) ? off.yaw : 0,
      Number.isFinite(off.x) ? off.x : 0,
      Number.isFinite(off.z) ? off.z : 0,
      Number.isFinite(off.y) ? off.y : 0,
    );

    const rawBounds = Array.isArray(st.bounds) && st.bounds.length >= 3 ? st.bounds : DEFAULT_XR_BOUNDS;
    const corners = [];
    let minZ = -1.0;
    let hasCustom = false;
    for (let i = 0; i < rawBounds.length; i++) {
      const b = rawBounds[i];
      const bx = Array.isArray(b) ? b[0] : (b && b.x);
      const bz = Array.isArray(b) ? b[1] : (b && b.z);
      if (!Number.isFinite(bx) || !Number.isFinite(bz)) continue;
      if (!hasCustom) {
        minZ = bz;
        hasCustom = true;
      } else if (bz < minZ) {
        minZ = bz;
      }
      corners.push(m4TransformPoint(rig, [bx, FLOOR_GIZMO_Y, bz]));
    }
    if (corners.length >= 3) {
      for (let i = 0; i < corners.length; i++) {
        pushLine(this._depthLines, corners[i], corners[(i + 1) % corners.length], col, 0.82);
      }
    }

    // Front -Z facing tick + subtle chevron + origin cross.
    const frontZ = Math.min(-0.2, minZ);
    const f0 = m4TransformPoint(rig, [0, FLOOR_GIZMO_Y, frontZ]);
    const f1 = m4TransformPoint(rig, [0, FLOOR_GIZMO_Y, frontZ - 0.30]);
    const fL = m4TransformPoint(rig, [-0.07, FLOOR_GIZMO_Y, frontZ - 0.21]);
    const fR = m4TransformPoint(rig, [0.07, FLOOR_GIZMO_Y, frontZ - 0.21]);
    pushLine(this._depthLines, f0, f1, col, 0.90);
    pushLine(this._depthLines, f1, fL, col, 0.85);
    pushLine(this._depthLines, f1, fR, col, 0.85);

    pushLine(
      this._depthLines,
      m4TransformPoint(rig, [-0.12, FLOOR_GIZMO_Y, 0]),
      m4TransformPoint(rig, [0.12, FLOOR_GIZMO_Y, 0]),
      col, 0.78,
    );
    pushLine(
      this._depthLines,
      m4TransformPoint(rig, [0, FLOOR_GIZMO_Y, -0.12]),
      m4TransformPoint(rig, [0, FLOOR_GIZMO_Y, 0.12]),
      col, 0.78,
    );

    // Hide the local headset box during the XR eye pass so it never covers the wearer's eyes.
    if (!ctx.isXr && st.head) {
      const hp = readPose(st.head);
      if (hp) this._emitHeadset(hp, col, 1.0);
    }

    if (Array.isArray(st.controllers)) {
      for (let i = 0; i < st.controllers.length && i < 2; i++) {
        const cp = readPose(st.controllers[i]);
        if (cp) this._emitController(cp, col, 1.0);
      }
    }

    // X1 alignment breadcrumbs: cyan at headset, green (skeleton) / amber (centroid) at body, plus tether.
    if (Array.isArray(st.breadcrumbs)) {
      const xrCol = [LIN_CRUMB_XR[0] * 1.4, LIN_CRUMB_XR[1] * 1.4, LIN_CRUMB_XR[2] * 1.4];
      for (let i = 0; i < st.breadcrumbs.length; i++) {
        const bc = st.breadcrumbs[i];
        if (!bc) continue;
        const xw = readVec3(bc.xrWorld);
        const bw = readVec3(bc.bodyWorld);
        const isSkel = bc.source === 'skeleton';
        const baseB = isSkel ? LIN_CRUMB_SKEL : LIN_CRUMB_CENT;
        const bCol = [baseB[0] * 1.45, baseB[1] * 1.45, baseB[2] * 1.45];
        if (xw) {
          this._spheres.push10(xw[0], xw[1], xw[2], 0.045, xrCol[0], xrCol[1], xrCol[2], 0.30, 0.90, 2.2);
        }
        if (bw) {
          this._spheres.push10(bw[0], bw[1], bw[2], 0.055, bCol[0], bCol[1], bCol[2], 0.32, 0.92, 2.2);
        }
        if (xw && bw) {
          pushLine(this._depthLines, xw, bw, xrCol, 0.55, bCol, 0.55);
        }
      }
    }
  }

  _emitRemoteXr(nowMs) {
    if (this._remoteXr.size === 0) return;
    const col = [LIN_XR_REMOTE[0] * 1.25, LIN_XR_REMOTE[1] * 1.25, LIN_XR_REMOTE[2] * 1.25];
    for (const [sid, peer] of this._remoteXr) {
      const alpha = fadeFactor(nowMs - peer.t, REMOTE_XR_FADE_START_MS, REMOTE_XR_TIMEOUT_MS);
      if (alpha <= 0) {
        this._remoteXr.delete(sid);
        continue;
      }
      if (peer.rect && peer.rect.length >= 3) {
        const pts = [];
        for (let i = 0; i < peer.rect.length; i++) {
          const p = readVec3(peer.rect[i]);
          if (p) pts.push(p);
        }
        if (pts.length >= 3) {
          for (let i = 0; i < pts.length; i++) {
            pushLine(this._depthLines, pts[i], pts[(i + 1) % pts.length], col, 0.72 * alpha);
          }
        }
      }
      if (peer.head) {
        const hp = readPose(peer.head);
        if (hp) this._emitHeadset(hp, col, alpha);
      }
      if (peer.ctl) {
        for (let i = 0; i < peer.ctl.length && i < 2; i++) {
          const cp = readPose(peer.ctl[i]);
          if (cp) this._emitController(cp, col, alpha);
        }
      }
    }
  }

  _emitCalibBalls(ctx, nowMs) {
    if (this._calibBalls.size === 0) return;
    const capMat = ctx.captureMat;
    const axX = [1, 0, 0];
    const axY = [0, 1, 0];
    const axZ = [0, 0, 1];

    for (const [sid, b] of this._calibBalls) {
      const fade = fadeFactor(nowMs - b.t, CALIB_BALL_FADE_START_MS, CALIB_BALL_STALE_MS);
      if (fade <= 0) {
        this._calibBalls.delete(sid);
        continue;
      }
      const wp = capMat ? m4TransformPoint(capMat, b.c) : b.c;
      if (!v3IsFinite(wp)) continue;

      let base, boost, fillA, rimA, ringA;
      if (b.cap) {
        base = LIN_CAP;
        boost = 1.75;
        fillA = 0.34;
        rimA = 0.92;
        ringA = 0.96;
      } else if (b.mismatch) {
        base = LIN_XR_REJECT;
        boost = 1.65;
        fillA = 0.28;
        rimA = 0.90;
        ringA = 0.94;
      } else if (b.still) {
        base = LIN_STILL;
        boost = 1.55;
        fillA = 0.25;
        rimA = 0.86;
        ringA = 0.90;
      } else {
        base = getSensorStyle(sid).linear;
        boost = 1.3;
        fillA = 0.16;
        rimA = 0.72;
        ringA = 0.78;
      }
      const col = [base[0] * boost, base[1] * boost, base[2] * boost];
      this._spheres.push10(
        wp[0], wp[1], wp[2], b.radius,
        col[0], col[1], col[2],
        fillA * fade, rimA * fade, 2.4,
      );

      // Crisp equatorial + two orthogonal meridian rings at exact sphere radius.
      const rr = b.radius * 1.002;
      const ra = ringA * fade;
      pushCircle(this._depthLines, wp, axX, axZ, rr, 32, col, ra);
      pushCircle(this._depthLines, wp, axX, axY, rr, 32, col, ra * 0.72);
      pushCircle(this._depthLines, wp, axZ, axY, rr, 32, col, ra * 0.72);

      // Subtle center reticle tick.
      const tick = Math.min(b.radius * 0.28, 0.025);
      pushLine(this._depthLines, [wp[0] - tick, wp[1], wp[2]], [wp[0] + tick, wp[1], wp[2]], col, ra * 0.85);
      pushLine(this._depthLines, [wp[0], wp[1] - tick, wp[2]], [wp[0], wp[1] + tick, wp[2]], col, ra * 0.85);
      pushLine(this._depthLines, [wp[0], wp[1], wp[2] - tick], [wp[0], wp[1], wp[2] + tick], col, ra * 0.85);
    }
  }

  _emitGravity() {
    const shaftLen = 0.28;
    const headLen = 0.045;
    const headSpread = 0.020;
    const baseTick = 0.018;

    for (let i = 0; i < this._gravity.length; i++) {
      const e = this._gravity[i];
      if (!e || !v3IsFinite(e.origin) || !v3IsFinite(e.down)) continue;
      if (v3Len(e.down) < 1e-6) continue;
      const o = e.origin;
      const d = v3Norm(e.down, [0, -1, 0]);
      const { u, v } = makePerpBasis(d);
      const srgb = e.color && v3IsFinite(e.color) ? e.color : DEFAULT_GRAVITY_SRGB;
      const lin = srgbToLin3(srgb);
      const col = [lin[0] * 1.35, lin[1] * 1.35, lin[2] * 1.35];

      const tip = [o[0] + d[0] * shaftLen, o[1] + d[1] * shaftLen, o[2] + d[2] * shaftLen];
      const neck = [tip[0] - d[0] * headLen, tip[1] - d[1] * headLen, tip[2] - d[2] * headLen];
      pushLine(this._depthLines, o, tip, col, 0.55, col, 0.90);

      // Base perpendicular tick.
      pushLine(
        this._depthLines,
        [o[0] - u[0] * baseTick, o[1] - u[1] * baseTick, o[2] - u[2] * baseTick],
        [o[0] + u[0] * baseTick, o[1] + u[1] * baseTick, o[2] + u[2] * baseTick],
        col, 0.65,
      );
      // 4-fin arrowhead.
      for (const s of [-1, 1]) {
        pushLine(
          this._depthLines,
          tip,
          [neck[0] + u[0] * s * headSpread, neck[1] + u[1] * s * headSpread, neck[2] + u[2] * s * headSpread],
          col, 0.88,
        );
        pushLine(
          this._depthLines,
          tip,
          [neck[0] + v[0] * s * headSpread, neck[1] + v[1] * s * headSpread, neck[2] + v[2] * s * headSpread],
          col, 0.88,
        );
      }
    }
  }

  _emitJointSprite(pos, col, alpha, eye, projScale, dpr, scale = 1.0) {
    const dist = Math.max(v3Len(v3Sub(eye, pos)), 0.25);
    const sz = clamp(
      ((0.032 * projScale) / dist + 4.2 * dpr) * scale,
      6.5 * dpr,
      16.0 * dpr,
    );
    this._joints.push8(
      pos[0], pos[1], pos[2],
      col[0], col[1], col[2],
      Math.min(sz, this._maxPointSize),
      alpha,
    );
  }

  _emitCocoSkeleton(jointMap, capMat, boneCol, jointCol, alpha, eye, projScale, dpr, widthScale) {
    const worldPts = new Map();
    for (const [jid, r] of jointMap) {
      const wp = capMat ? m4TransformPoint(capMat, [r.x, r.y, r.z]) : [r.x, r.y, r.z];
      if (v3IsFinite(wp)) worldPts.set(jid, wp);
    }
    if (worldPts.size === 0) return;

    for (let i = 0; i < COCO17_BONES.length; i++) {
      const [a, b] = COCO17_BONES[i];
      const pa = worldPts.get(a);
      const pb = worldPts.get(b);
      if (pa && pb) {
        pushBoneRibbon(this._boneBack, this._boneCore, pa, pb, eye, projScale, dpr, boneCol, alpha, widthScale);
      }
    }

    // Connect nose (0) to shoulder midpoint (5, 6) so the head anchors to the torso.
    const nose = worldPts.get(0);
    const ls = worldPts.get(5);
    const rs = worldPts.get(6);
    if (nose && ls && rs) {
      const neck = [(ls[0] + rs[0]) * 0.5, (ls[1] + rs[1]) * 0.5, (ls[2] + rs[2]) * 0.5];
      pushBoneRibbon(this._boneBack, this._boneCore, nose, neck, eye, projScale, dpr, boneCol, alpha, widthScale * 0.9);
    }

    // Support the node's default `minimal` preset (0, 5, 6, 9, 10, 11, 12) where elbows are omitted.
    const lw = worldPts.get(9);
    const rw = worldPts.get(10);
    if (ls && lw && !worldPts.has(7)) {
      pushBoneRibbon(this._boneBack, this._boneCore, ls, lw, eye, projScale, dpr, boneCol, alpha * 0.85, widthScale * 0.85);
    }
    if (rs && rw && !worldPts.has(8)) {
      pushBoneRibbon(this._boneBack, this._boneCore, rs, rw, eye, projScale, dpr, boneCol, alpha * 0.85, widthScale * 0.85);
    }

    for (const wp of worldPts.values()) {
      this._emitJointSprite(wp, jointCol, 0.96 * alpha, eye, projScale, dpr, widthScale);
    }
  }

  _emitSkeletons(ctx, perCameraSkeletons, nowMs) {
    const eye = ctx.camPos || [0, 1.5, 3];
    const projScale = Number.isFinite(ctx.projScale) ? ctx.projScale : 600;
    const dpr = Number.isFinite(ctx.dpr) && ctx.dpr > 0 ? ctx.dpr : 1;

    // 1. K4AS demo skeleton (already in world space).
    if (this._demoSkeleton) {
      const { joints, bones } = this._demoSkeleton;
      for (let i = 0; i < bones.length; i++) {
        const pair = bones[i];
        if (!pair) continue;
        const j0 = joints[pair[0]];
        const j1 = joints[pair[1]];
        if (v3IsFinite(j0) && v3IsFinite(j1)) {
          pushBoneRibbon(this._boneBack, this._boneCore, j0, j1, eye, projScale, dpr, LIN_DEMO_BONE, 1.0, 1.0);
        }
      }
      for (let i = 0; i < joints.length; i++) {
        const j = joints[i];
        if (v3IsFinite(j)) {
          this._emitJointSprite(j, LIN_DEMO_JOINT, 0.96, eye, projScale, dpr, 1.0);
        }
      }
    }

    // 2. Live skeletons: fused-first; auto-hide per-sensor while fused is fresh
    //    within FUSED_ACTIVE_MS unless perCameraSkeletons is explicitly true.
    const fusedFresh =
      Number.isFinite(this._fusedTrack.lastUpdate) &&
      nowMs - this._fusedTrack.lastUpdate < FUSED_ACTIVE_MS &&
      this._fusedTrack.current.size > 0;
    const fusedSample = sampleSkeletonTrack(this._fusedTrack, nowMs);

    if (!fusedFresh || perCameraSkeletons) {
      const alphaMul = fusedFresh ? 0.62 : 1.0;
      const widthMul = fusedFresh ? 0.78 : 0.95;
      for (const [sid, track] of this._sensorTracks) {
        const s = sampleSkeletonTrack(track, nowMs);
        if (!s) continue;
        const lin = getSensorStyle(sid).linear;
        const boneCol = [lin[0] * 1.85, lin[1] * 1.85, lin[2] * 1.85];
        this._emitCocoSkeleton(
          s.joints, ctx.captureMat, boneCol, lin, s.alpha * alphaMul, eye, projScale, dpr, widthMul,
        );
      }
    }

    // Draw fused skeleton on top of any per-camera comparison skeletons.
    if (fusedSample) {
      this._emitCocoSkeleton(
        fusedSample.joints, ctx.captureMat, LIN_FUSED_BONE, LIN_FUSED_JOINT, fusedSample.alpha, eye, projScale, dpr, 1.0,
      );
    }
  }

  /**
   * Build and upload all dynamic overlay VBOs once per frame (call before a
   * WebXR stereo eye loop so left and right eyes reuse the uploaded buffers).
   */
  prepare(ctx, opts = {}) {
    const p = this._prepared;
    p.triOff = 0; p.triCount = 0;
    p.lineOff = 0; p.lineCount = 0;
    p.backOff = 0; p.backCount = 0;
    p.coreOff = 0; p.coreCount = 0;
    p.sphereCount = 0; p.jointCount = 0; p.total = 0;

    if (this._disposed || !ctx || ctx.isReflection) return false;
    if (this.gl && typeof this.gl.isContextLost === 'function' && this.gl.isContextLost()) return false;
    const {
      showSkeleton = true,
      perCameraSkeletons = false,
      showXrGizmo = true,
      showGravity = false,
      nowMs = defaultNowMs(),
    } = opts || {};

    this._depthLines.reset();
    this._depthTris.reset();
    this._spheres.reset();
    this._boneBack.reset();
    this._boneCore.reset();
    this._joints.reset();

    if (showXrGizmo) {
      this._emitLocalXr(ctx);
      this._emitRemoteXr(nowMs);
    } else if (this._remoteXr.size > 0) {
      // Still prune expired remote peers while hidden.
      for (const [sid, peer] of this._remoteXr) {
        if (nowMs - peer.t >= REMOTE_XR_TIMEOUT_MS) this._remoteXr.delete(sid);
      }
    }

    this._emitCalibBalls(ctx, nowMs);
    this._emitAvatarGuide(ctx);
    if (showGravity && this._gravity.length > 0) {
      this._emitGravity();
    }
    if (showSkeleton) {
      this._emitSkeletons(ctx, Boolean(perCameraSkeletons), nowMs);
    }

    const nDepthTris = this._depthTris.len / 7;
    const nDepthLines = this._depthLines.len / 7;
    const nSpheres = this._spheres.len / 10;
    const nBoneBack = this._boneBack.len / 7;
    const nBoneCore = this._boneCore.len / 7;
    const nJoints = this._joints.len / 8;
    const total = nDepthTris + nDepthLines + nSpheres + nBoneBack + nBoneCore + nJoints;
    p.total = total;
    if (total === 0) return false;

    const gl = this.gl;
    if (nSpheres > 0) {
      uploadDynamicBuffer(gl, this._sphereInstBuf, this._spheres.view());
      p.sphereCount = nSpheres;
    }

    const colorFloats = this._depthTris.len + this._depthLines.len + this._boneBack.len + this._boneCore.len;
    if (colorFloats > 0) {
      this._colorPack.reset();
      this._colorPack.ensure(colorFloats);
      const dst = this._colorPack.data;
      let offFloats = 0;
      let offVerts = 0;
      if (this._depthTris.len > 0) {
        dst.set(this._depthTris.view(), offFloats);
        p.triOff = offVerts;
        p.triCount = nDepthTris;
        offFloats += this._depthTris.len;
        offVerts += nDepthTris;
      }
      if (this._depthLines.len > 0) {
        dst.set(this._depthLines.view(), offFloats);
        p.lineOff = offVerts;
        p.lineCount = nDepthLines;
        offFloats += this._depthLines.len;
        offVerts += nDepthLines;
      }
      if (this._boneBack.len > 0) {
        dst.set(this._boneBack.view(), offFloats);
        p.backOff = offVerts;
        p.backCount = nBoneBack;
        offFloats += this._boneBack.len;
        offVerts += nBoneBack;
      }
      if (this._boneCore.len > 0) {
        dst.set(this._boneCore.view(), offFloats);
        p.coreOff = offVerts;
        p.coreCount = nBoneCore;
        offFloats += this._boneCore.len;
        offVerts += nBoneCore;
      }
      this._colorPack.len = offFloats;
      uploadDynamicBuffer(gl, this._colorBuf, this._colorPack.view());
    }

    if (nJoints > 0) {
      uploadDynamicBuffer(gl, this._jointBuf, this._joints.view());
      p.jointCount = nJoints;
    }

    return true;
  }

  /**
   * Render active 3D overlays into the currently bound framebuffer.
   * Restores canonical default draw state without synchronous GL readbacks;
   * never touches FBO or viewport. Pass `opts.prepared = true` after calling
   * `prepare()` once before a WebXR stereo eye loop.
   */
  render(ctx, opts = {}) {
    if (this._disposed || !ctx || ctx.isReflection) return;
    if (this.gl && typeof this.gl.isContextLost === 'function' && this.gl.isContextLost()) return;
    if (!opts || !opts.prepared) {
      if (!this.prepare(ctx, opts)) return;
    }

    const p = this._prepared;
    if (p.total === 0) return;

    const gl = this.gl;
    const direct = Boolean(ctx.directOutput);
    const exposure = Number.isFinite(ctx.exposure) ? ctx.exposure : 1.0;
    const eye = ctx.camPos || [0, 1.5, 3];

    try {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.frontFace(gl.CCW);

      // 1. Depth-tested translucent Fresnel spheres (calib balls, controllers, breadcrumbs).
      if (p.sphereCount > 0) {
        gl.enable(gl.DEPTH_TEST);
        gl.depthFunc(gl.LEQUAL);
        gl.enable(gl.CULL_FACE);
        gl.cullFace(gl.BACK);
        gl.useProgram(this._sphereProg.prog);
        const u = this._sphereProg.u;
        if (u.uViewProj != null) gl.uniformMatrix4fv(u.uViewProj, false, ctx.viewProj);
        if (u.uCamPos != null) gl.uniform3f(u.uCamPos, eye[0], eye[1], eye[2]);
        bindDirectOutputUniforms(gl, u, direct, exposure);
        gl.bindVertexArray(this._sphereVao);
        gl.drawElementsInstanced(gl.TRIANGLES, this._sphereIndexCount, gl.UNSIGNED_SHORT, 0, p.sphereCount);
      }

      // 2. Depth-tested colored triangles (headset box + visor) and lines (gizmos, rings, gravity).
      if (p.triCount > 0 || p.lineCount > 0) {
        gl.enable(gl.DEPTH_TEST);
        gl.depthFunc(gl.LEQUAL);
        gl.useProgram(this._colorProg.prog);
        const u = this._colorProg.u;
        if (u.uViewProj != null) gl.uniformMatrix4fv(u.uViewProj, false, ctx.viewProj);
        bindDirectOutputUniforms(gl, u, direct, exposure);
        gl.bindVertexArray(this._colorVao);

        if (p.triCount > 0) {
          gl.enable(gl.CULL_FACE);
          gl.cullFace(gl.BACK);
          gl.drawArrays(gl.TRIANGLES, p.triOff, p.triCount);
        }
        if (p.lineCount > 0) {
          gl.disable(gl.CULL_FACE);
          gl.drawArrays(gl.LINES, p.lineOff, p.lineCount);
        }
      }

      // 3. X-ray skeleton bone ribbons (dark backing then crisp HDR core) so bones
      //    stay readable inside dense point clouds and meshes.
      if (p.backCount > 0 || p.coreCount > 0) {
        gl.disable(gl.DEPTH_TEST);
        gl.disable(gl.CULL_FACE);
        gl.useProgram(this._colorProg.prog);
        const u = this._colorProg.u;
        if (u.uViewProj != null) gl.uniformMatrix4fv(u.uViewProj, false, ctx.viewProj);
        bindDirectOutputUniforms(gl, u, direct, exposure);
        gl.bindVertexArray(this._colorVao);
        if (p.backCount > 0) {
          gl.drawArrays(gl.TRIANGLES, p.backOff, p.backCount);
        }
        if (p.coreCount > 0) {
          gl.drawArrays(gl.TRIANGLES, p.coreOff, p.coreCount);
        }
      }

      // 4. X-ray ringed joint sprites.
      if (p.jointCount > 0) {
        gl.disable(gl.DEPTH_TEST);
        gl.disable(gl.CULL_FACE);
        gl.useProgram(this._jointProg.prog);
        const u = this._jointProg.u;
        if (u.uViewProj != null) gl.uniformMatrix4fv(u.uViewProj, false, ctx.viewProj);
        bindDirectOutputUniforms(gl, u, direct, exposure);
        gl.bindVertexArray(this._jointVao);
        gl.drawArrays(gl.POINTS, 0, p.jointCount);
      }
    } finally {
      restoreDefaultDrawState(gl);
    }
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    const gl = this.gl;
    if (!gl) return;
    if (this._colorVao) gl.deleteVertexArray(this._colorVao);
    if (this._sphereVao) gl.deleteVertexArray(this._sphereVao);
    if (this._jointVao) gl.deleteVertexArray(this._jointVao);
    deleteDynamicBuffer(gl, this._colorBuf);
    deleteDynamicBuffer(gl, this._sphereInstBuf);
    deleteDynamicBuffer(gl, this._jointBuf);
    if (this._sphereVbo) gl.deleteBuffer(this._sphereVbo);
    if (this._sphereIbo) gl.deleteBuffer(this._sphereIbo);
    if (this._colorProg && this._colorProg.prog) gl.deleteProgram(this._colorProg.prog);
    if (this._sphereProg && this._sphereProg.prog) gl.deleteProgram(this._sphereProg.prog);
    if (this._jointProg && this._jointProg.prog) gl.deleteProgram(this._jointProg.prog);
    this._colorVao = null;
    this._sphereVao = null;
    this._jointVao = null;
    this._sphereVbo = null;
    this._sphereIbo = null;
    this._colorProg = null;
    this._sphereProg = null;
    this._jointProg = null;
    this.clearSkeletons();
    this._calibBalls.clear();
    this._remoteXr.clear();
    this._localXr = null;
    this._gravity = [];
  }
}
