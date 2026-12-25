// Deterministic 10-bone COCO-17 kinematic rig and LBS skinning for 3DGS avatars.
// Exact JS mirror of `central/avatar_rig.py` (keep both in sync).
//
// Coordinate convention (matches central/geometry.py and central/skeleton_fusion.py):
//   - Right-handed Y-up metres.
//   - Upright subject facing +Z:
//       +X = subject's anatomical LEFT (COCO 5/7/9/11/13/15, viewer's right)
//       +Y = UP (hip midpoint -> shoulder midpoint)
//       +Z = FORWARD (cross(X, Y), toward nose/toes)
//   - Bone frame `R` in `rest_bones` / `buildBoneFrames` has orthonormal columns
//     `[x, y, z]` with `det(R) = +1`, stored as 9 ROW-MAJOR floats (matching
//     CPG1 metadata and Python).
//   - `computeSkinningMatrices` outputs COLUMN-MAJOR `Float32Array(numBones * 16)`
//     ready for `gl.uniformMatrix4fv(loc, false, mats)` in WebGL2.
//
// Zero external dependencies and zero protocol/ imports.

export const J_NOSE = 0;
export const J_L_EYE = 1;
export const J_R_EYE = 2;
export const J_L_EAR = 3;
export const J_R_EAR = 4;
export const J_L_SHOULDER = 5;
export const J_R_SHOULDER = 6;
export const J_L_ELBOW = 7;
export const J_R_ELBOW = 8;
export const J_L_WRIST = 9;
export const J_R_WRIST = 10;
export const J_L_HIP = 11;
export const J_R_HIP = 12;
export const J_L_KNEE = 13;
export const J_R_KNEE = 14;
export const J_L_ANKLE = 15;
export const J_R_ANKLE = 16;

export const BONE_NAMES = Object.freeze([
  'torso',        // 0
  'head',         // 1
  'l_upper_arm',  // 2
  'l_forearm',    // 3
  'r_upper_arm',  // 4
  'r_forearm',    // 5
  'l_thigh',      // 6
  'l_shin',       // 7
  'r_thigh',      // 8
  'r_shin',       // 9
]);

export const BONE_PARENTS = Object.freeze([-1, 0, 0, 2, 0, 4, 0, 6, 0, 8]);
export const NUM_BONES = 10;

export const BONE_TORSO = 0;
export const BONE_HEAD = 1;
export const BONE_L_UPPER_ARM = 2;
export const BONE_L_FOREARM = 3;
export const BONE_R_UPPER_ARM = 4;
export const BONE_R_FOREARM = 5;
export const BONE_L_THIGH = 6;
export const BONE_L_SHIN = 7;
export const BONE_R_THIGH = 8;
export const BONE_R_SHIN = 9;

export const DEFAULT_MIN_CONF = 0.05;

// Reference adult segment lengths (metres) used only when joints are missing
// and no `restBones` are supplied.
const REF_TORSO_LEN = 0.48;
const REF_HEAD_LEN = 0.20;
const REF_UPPER_ARM_LEN = 0.28;
const REF_FOREARM_LEN = 0.25;
const REF_THIGH_LEN = 0.44;
const REF_SHIN_LEN = 0.43;
const REF_SHOULDER_HALF_W = 0.17;
const REF_HIP_HALF_W = 0.095;

// Default upright neutral A-pose COCO-17 joints (facing +Z, feet near y=0).
export const DEFAULT_REST_JOINTS = Object.freeze({
  0: Object.freeze([0.00, 1.62, 0.06, 1.0]),
  1: Object.freeze([0.03, 1.65, 0.05, 1.0]),
  2: Object.freeze([-0.03, 1.65, 0.05, 1.0]),
  3: Object.freeze([0.07, 1.63, 0.00, 1.0]),
  4: Object.freeze([-0.07, 1.63, 0.00, 1.0]),
  5: Object.freeze([0.17, 1.42, 0.00, 1.0]),
  6: Object.freeze([-0.17, 1.42, 0.00, 1.0]),
  7: Object.freeze([0.28, 1.16, 0.00, 1.0]),
  8: Object.freeze([-0.28, 1.16, 0.00, 1.0]),
  9: Object.freeze([0.36, 0.92, 0.02, 1.0]),
  10: Object.freeze([-0.36, 0.92, 0.02, 1.0]),
  11: Object.freeze([0.095, 0.94, 0.00, 1.0]),
  12: Object.freeze([-0.095, 0.94, 0.00, 1.0]),
  13: Object.freeze([0.105, 0.50, 0.00, 1.0]),
  14: Object.freeze([-0.105, 0.50, 0.00, 1.0]),
  15: Object.freeze([0.11, 0.07, 0.00, 1.0]),
  16: Object.freeze([-0.11, 0.07, 0.00, 1.0]),
});

const INT_KEY_RE = /^\s*[+-]?\d+\s*$/;

// ---------------------------------------------------------------------------
// Float64 3D vector and row-major 3x3 matrix helpers (mirroring NumPy f64)
// ---------------------------------------------------------------------------

function vAdd(a, b) {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

function vSub(a, b) {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function vScale(a, s) {
  return [a[0] * s, a[1] * s, a[2] * s];
}

function vNeg(a) {
  return [-a[0], -a[1], -a[2]];
}

function vMid(a, b) {
  return [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])];
}

function vDot(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function vCross(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function vNorm(v) {
  return Math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

function vNormalize(v, fallback = null, eps = 1e-8) {
  const n = vNorm(v);
  if (n > eps && Number.isFinite(n)) {
    return [v[0] / n, v[1] / n, v[2] / n];
  }
  if (fallback !== null && fallback !== undefined) {
    return [fallback[0], fallback[1], fallback[2]];
  }
  return [0.0, 1.0, 0.0];
}

function orthoUnit(vec, axis, fallback = null) {
  let d = vDot(vec, axis);
  let p = [vec[0] - d * axis[0], vec[1] - d * axis[1], vec[2] - d * axis[2]];
  let n = vNorm(p);
  if (n > 1e-6 && Number.isFinite(n)) {
    return [p[0] / n, p[1] / n, p[2] / n];
  }
  if (fallback !== null && fallback !== undefined) {
    d = vDot(fallback, axis);
    p = [fallback[0] - d * axis[0], fallback[1] - d * axis[1], fallback[2] - d * axis[2]];
    n = vNorm(p);
    if (n > 1e-6 && Number.isFinite(n)) {
      return [p[0] / n, p[1] / n, p[2] / n];
    }
  }
  const basis = Math.abs(axis[0]) < 0.9 ? [1.0, 0.0, 0.0] : [0.0, 0.0, 1.0];
  d = vDot(basis, axis);
  p = [basis[0] - d * axis[0], basis[1] - d * axis[1], basis[2] - d * axis[2]];
  const inv = 1.0 / Math.max(vNorm(p), 1e-12);
  return [p[0] * inv, p[1] * inv, p[2] * inv];
}

// Row-major 3x3 rotation matrix whose columns are xAxis, yAxis, zAxis.
function colsToRot(xAxis, yAxis, zAxis) {
  return [
    xAxis[0], yAxis[0], zAxis[0],
    xAxis[1], yAxis[1], zAxis[1],
    xAxis[2], yAxis[2], zAxis[2],
  ];
}

function rCol(R, col) {
  return [R[col], R[3 + col], R[6 + col]];
}

function rMul(A, B) {
  return [
    A[0] * B[0] + A[1] * B[3] + A[2] * B[6],
    A[0] * B[1] + A[1] * B[4] + A[2] * B[7],
    A[0] * B[2] + A[1] * B[5] + A[2] * B[8],
    A[3] * B[0] + A[4] * B[3] + A[5] * B[6],
    A[3] * B[1] + A[4] * B[4] + A[5] * B[7],
    A[3] * B[2] + A[4] * B[5] + A[5] * B[8],
    A[6] * B[0] + A[7] * B[3] + A[8] * B[6],
    A[6] * B[1] + A[7] * B[4] + A[8] * B[7],
    A[6] * B[2] + A[7] * B[5] + A[8] * B[8],
  ];
}

function rMulVec(R, v) {
  return [
    R[0] * v[0] + R[1] * v[1] + R[2] * v[2],
    R[3] * v[0] + R[4] * v[1] + R[5] * v[2],
    R[6] * v[0] + R[7] * v[1] + R[8] * v[2],
  ];
}

function rTMulVec(R, v) {
  return [
    R[0] * v[0] + R[3] * v[1] + R[6] * v[2],
    R[1] * v[0] + R[4] * v[1] + R[7] * v[2],
    R[2] * v[0] + R[5] * v[1] + R[8] * v[2],
  ];
}

function rMulRT(A, B) {
  // A @ B.T for row-major 3x3 matrices.
  return [
    A[0] * B[0] + A[1] * B[1] + A[2] * B[2],
    A[0] * B[3] + A[1] * B[4] + A[2] * B[5],
    A[0] * B[6] + A[1] * B[7] + A[2] * B[8],
    A[3] * B[0] + A[4] * B[1] + A[5] * B[2],
    A[3] * B[3] + A[4] * B[4] + A[5] * B[5],
    A[3] * B[6] + A[4] * B[7] + A[5] * B[8],
    A[6] * B[0] + A[7] * B[1] + A[8] * B[2],
    A[6] * B[3] + A[7] * B[4] + A[8] * B[5],
    A[6] * B[6] + A[7] * B[7] + A[8] * B[8],
  ];
}

function flattenRowMajor3x3(R) {
  if (!R) return null;
  if (Array.isArray(R[0]) || ArrayBuffer.isView(R[0])) {
    if (R.length < 3 || R[0].length < 3 || R[1].length < 3 || R[2].length < 3) return null;
    return [
      Number(R[0][0]), Number(R[0][1]), Number(R[0][2]),
      Number(R[1][0]), Number(R[1][1]), Number(R[1][2]),
      Number(R[2][0]), Number(R[2][1]), Number(R[2][2]),
    ];
  }
  if (R.length < 9) return null;
  return [
    Number(R[0]), Number(R[1]), Number(R[2]),
    Number(R[3]), Number(R[4]), Number(R[5]),
    Number(R[6]), Number(R[7]), Number(R[8]),
  ];
}

/**
 * Return a row-major 9-element SO(3) matrix rotating unit vector `u` onto unit
 * vector `v` via the minimal-angle Rodrigues rotation (no twist).
 * Mirrors `central.avatar_rig.shortest_arc_rotation`.
 */
export function shortestArcRotation(uIn, vIn, fallbackAxis = null) {
  const u = vNormalize(uIn);
  const v = vNormalize(vIn, u);
  const c = vDot(u, v);
  if (c > 1.0 - 1e-8) {
    return [1, 0, 0, 0, 1, 0, 0, 0, 1];
  }
  if (c < -1.0 + 1e-6) {
    const a = orthoUnit(fallbackAxis !== null && fallbackAxis !== undefined ? fallbackAxis : [1, 0, 0], u);
    const ax = a[0], ay = a[1], az = a[2];
    return [
      2 * ax * ax - 1, 2 * ax * ay,     2 * ax * az,
      2 * ay * ax,     2 * ay * ay - 1, 2 * ay * az,
      2 * az * ax,     2 * az * ay,     2 * az * az - 1,
    ];
  }
  const kx = u[1] * v[2] - u[2] * v[1];
  const ky = u[2] * v[0] - u[0] * v[2];
  const kz = u[0] * v[1] - u[1] * v[0];
  const s = 1.0 / (1.0 + c);
  // I + K + (K @ K) * s
  return [
    1.0 + (-kz * kz - ky * ky) * s, -kz + (kx * ky) * s,             ky + (kx * kz) * s,
    kz + (kx * ky) * s,             1.0 + (-kz * kz - kx * kx) * s, -kx + (ky * kz) * s,
    -ky + (kx * kz) * s,            kx + (ky * kz) * s,              1.0 + (-ky * ky - kx * kx) * s,
  ];
}

function parseJointEntry(val) {
  if (!val || typeof val !== 'object') return null;
  let x, y, z, conf;
  if (Array.isArray(val) && val.length === 2 && val[0] &&
      (Array.isArray(val[0]) || ArrayBuffer.isView(val[0]))) {
    const p = val[0];
    if (p.length < 3) return null;
    x = Number(p[0]);
    y = Number(p[1]);
    z = Number(p[2]);
    conf = Number(val[1]);
  } else if (typeof val.length === 'number' && val.length >= 3) {
    x = Number(val[0]);
    y = Number(val[1]);
    z = Number(val[2]);
    conf = val.length >= 4 && val[3] !== undefined && val[3] !== null ? Number(val[3]) : 1.0;
  } else if ('x' in val && 'y' in val && 'z' in val) {
    x = Number(val.x);
    y = Number(val.y);
    z = Number(val.z);
    conf = val.conf !== undefined && val.conf !== null ? Number(val.conf) : 1.0;
  } else {
    return null;
  }
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z) || !Number.isFinite(conf)) {
    return null;
  }
  return { pos: [x, y, z], conf };
}

/**
 * Normalize COCO-17 joints into `Map<number, { pos: [x, y, z], conf: number }>`.
 * Accepts dict (`{"0": [x,y,z,conf]}`), `Map`, or array (length <= 17, `null`
 * entries skipped), as well as `[[x,y,z], conf]` and `{x,y,z,conf}` entries.
 * Mirrors `central.avatar_rig.normalize_joints`.
 */
export function normalizeJoints(joints, minConf = DEFAULT_MIN_CONF) {
  const out = new Map();
  if (!joints || typeof joints !== 'object') return out;
  const thresh = Number.isFinite(minConf) ? minConf : DEFAULT_MIN_CONF;

  const insert = (rawKey, val) => {
    if (val === null || val === undefined) return;
    let jid;
    if (typeof rawKey === 'number') {
      jid = rawKey;
    } else if (typeof rawKey === 'string') {
      if (!INT_KEY_RE.test(rawKey)) return;
      jid = Number(rawKey);
    } else {
      return;
    }
    if (!Number.isInteger(jid) || jid < 0 || jid > 16) return;
    const parsed = parseJointEntry(val);
    if (!parsed || parsed.conf < thresh) return;
    out.set(jid, parsed);
  };

  if (joints instanceof Map) {
    for (const [k, v] of joints.entries()) insert(k, v);
  } else if (Array.isArray(joints)) {
    for (let i = 0; i < joints.length; i++) insert(i, joints[i]);
  } else {
    const keys = Object.keys(joints);
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i];
      insert(k, joints[k]);
    }
  }
  return out;
}

/** Return true if `joints` contains at least one valid shoulder or hip joint. */
export function hasTorsoAnchor(joints, minConf = DEFAULT_MIN_CONF) {
  const jmap = normalizeJoints(joints, minConf);
  return (
    jmap.has(J_L_SHOULDER) ||
    jmap.has(J_R_SHOULDER) ||
    jmap.has(J_L_HIP) ||
    jmap.has(J_R_HIP)
  );
}

function parseRestBones(restBones) {
  if (!Array.isArray(restBones) || restBones.length !== NUM_BONES) return null;
  const parsed = new Array(NUM_BONES);
  for (let i = 0; i < NUM_BONES; i++) {
    const b = restBones[i];
    if (!b || !b.origin || !b.end || b.origin.length < 3 || b.end.length < 3) return null;
    const R = flattenRowMajor3x3(b.R);
    if (!R) return null;
    parsed[i] = {
      origin: [Number(b.origin[0]), Number(b.origin[1]), Number(b.origin[2])],
      end: [Number(b.end[0]), Number(b.end[1]), Number(b.end[2])],
      R,
    };
  }
  return parsed;
}

function solveTwoBoneMid(start, end, l1, l2, pole, fallbackPole) {
  const diff = vSub(end, start);
  const d = vNorm(diff);
  const total = Math.max(l1 + l2, 1e-4);
  const ratio = l1 / total;
  if (d < 1e-4 || d >= total - 1e-6 || d <= Math.abs(l1 - l2) + 1e-4) {
    return vAdd(start, vScale(diff, ratio));
  }
  const u = vScale(diff, 1.0 / d);
  const a = (l1 * l1 - l2 * l2 + d * d) / (2.0 * d);
  const h2 = l1 * l1 - a * a;
  if (h2 <= 0.0) {
    return vAdd(start, vScale(diff, ratio));
  }
  const h = Math.sqrt(h2);
  const bendDir = orthoUnit(pole, u, fallbackPole);
  return [
    start[0] + a * u[0] + h * bendDir[0],
    start[1] + a * u[1] + h * bendDir[1],
    start[2] + a * u[2] + h * bendDir[2],
  ];
}

function makeBoneDict(idx, origin, end, R) {
  return {
    name: BONE_NAMES[idx],
    parent: BONE_PARENTS[idx],
    origin: [origin[0], origin[1], origin[2]],
    end: [end[0], end[1], end[2]],
    R: [R[0], R[1], R[2], R[3], R[4], R[5], R[6], R[7], R[8]],
  };
}

function swingLimbFrame(origin, end, rRef) {
  const diff = vSub(end, origin);
  const n = vNorm(diff);
  if (n < 1e-4) {
    return rRef.slice();
  }
  const d = [diff[0] / n, diff[1] / n, diff[2] / n];
  const yRef = rCol(rRef, 1);
  const xRef = rCol(rRef, 0);
  const Q = shortestArcRotation(yRef, d, xRef);
  const R = rMul(Q, rRef);
  const yB = d;
  const xB = orthoUnit(rCol(R, 0), yB, xRef);
  const zB = vNormalize(vCross(xB, yB));
  return colsToRot(xB, yB, zB);
}

/**
 * Compute the 10 deterministic orthonormal bone frames from COCO-17 Y-up
 * metre joints. Exact mirror of `central.avatar_rig.build_bone_frames`.
 *
 * Returns an array of 10 objects:
 *   `{ name, parent, origin: [x,y,z], end: [x,y,z], R: [9 row-major floats] }`
 */
export function buildBoneFrames(joints, restBones = null, minConf = DEFAULT_MIN_CONF) {
  const rest = parseRestBones(restBones);
  const jmap = normalizeJoints(joints, minConf);
  return buildBoneFramesFromMap(jmap, rest);
}

function buildBoneFramesFromMap(jmap, rest) {
  const get = (jid) => {
    const item = jmap.get(jid);
    return item ? item.pos : null;
  };

  const hasAnchor =
    jmap.has(J_L_SHOULDER) ||
    jmap.has(J_R_SHOULDER) ||
    jmap.has(J_L_HIP) ||
    jmap.has(J_R_HIP);

  if (!hasAnchor) {
    if (rest !== null) {
      return rest.map((b, i) => makeBoneDict(i, b.origin, b.end, b.R));
    }
    return buildBoneFrames(DEFAULT_REST_JOINTS, null, 0.0);
  }

  const restLen = (bIdx, defaultVal) => {
    if (rest === null) return defaultVal;
    const ln = vNorm(vSub(rest[bIdx].end, rest[bIdx].origin));
    return ln > 0.02 ? ln : defaultVal;
  };

  const restVecInLiveTorso = (vecWorld, rTorso) => {
    const rRt = rest[BONE_TORSO].R;
    return rMulVec(rTorso, rTMulVec(rRt, vecWorld));
  };

  const torsoLenRef = restLen(BONE_TORSO, REF_TORSO_LEN);
  let shHwRef = rest !== null
    ? 0.5 * vNorm(vSub(rest[BONE_L_UPPER_ARM].origin, rest[BONE_R_UPPER_ARM].origin))
    : REF_SHOULDER_HALF_W;
  if (shHwRef < 0.04) shHwRef = REF_SHOULDER_HALF_W;

  let hipHwRef = rest !== null
    ? 0.5 * vNorm(vSub(rest[BONE_L_THIGH].origin, rest[BONE_R_THIGH].origin))
    : REF_HIP_HALF_W;
  if (hipHwRef < 0.03) hipHwRef = REF_HIP_HALF_W;

  const jLs = get(J_L_SHOULDER);
  const jRs = get(J_R_SHOULDER);
  const jLh = get(J_L_HIP);
  const jRh = get(J_R_HIP);

  const restX = rest !== null ? rCol(rest[BONE_TORSO].R, 0) : [1.0, 0.0, 0.0];
  const restY = rest !== null ? rCol(rest[BONE_TORSO].R, 1) : [0.0, 1.0, 0.0];

  let shMid = null;
  if (jLs !== null && jRs !== null) {
    shMid = vMid(jLs, jRs);
  } else if (jLs !== null) {
    const xh = (jLh !== null && jRh !== null) ? vNormalize(vSub(jLh, jRh), restX) : restX;
    shMid = vSub(jLs, vScale(xh, shHwRef));
  } else if (jRs !== null) {
    const xh = (jLh !== null && jRh !== null) ? vNormalize(vSub(jLh, jRh), restX) : restX;
    shMid = vAdd(jRs, vScale(xh, shHwRef));
  }

  let hipMid;
  if (jLh !== null && jRh !== null) {
    hipMid = vMid(jLh, jRh);
  } else if (jLh !== null) {
    const xh = (jLs !== null && jRs !== null) ? vNormalize(vSub(jLs, jRs), restX) : restX;
    hipMid = vSub(jLh, vScale(xh, hipHwRef));
  } else if (jRh !== null) {
    const xh = (jLs !== null && jRs !== null) ? vNormalize(vSub(jLs, jRs), restX) : restX;
    hipMid = vAdd(jRh, vScale(xh, hipHwRef));
  } else {
    hipMid = vSub(shMid, vScale(restY, torsoLenRef));
  }

  if (shMid === null) {
    shMid = vAdd(hipMid, vScale(restY, torsoLenRef));
  }

  // 0. Torso frame: y = up (hipMid -> shMid), x = anatomical left (L - R),
  //    z = forward (x cross y). Upright facing +Z => rTorso == I_3.
  const yT = vNormalize(vSub(shMid, hipMid), restY, 1e-4);
  let leftRaw = [0.0, 0.0, 0.0];
  if (jLs !== null && jRs !== null) {
    leftRaw = vAdd(leftRaw, vSub(jLs, jRs));
  }
  if (jLh !== null && jRh !== null) {
    leftRaw = vAdd(leftRaw, vSub(jLh, jRh));
  }
  if (vNorm(leftRaw) < 1e-4) {
    if (jLs !== null && jRs !== null && vNorm(vSub(jLs, jRs)) >= 1e-4) {
      leftRaw = vSub(jLs, jRs);
    } else if (jLh !== null && jRh !== null && vNorm(vSub(jLh, jRh)) >= 1e-4) {
      leftRaw = vSub(jLh, jRh);
    } else {
      leftRaw = restX;
    }
  }
  const xT = orthoUnit(leftRaw, yT, restX);
  const zT = vNormalize(vCross(xT, yT));
  const rTorso = colsToRot(xT, yT, zT);

  // Downward-pointing torso-referenced frame for proximal limbs (det = +1):
  //   col0 = +xT (left), col1 = -yT (down), col2 = -zT (back).
  const negYT = vNeg(yT);
  const negZT = vNeg(zT);
  const rDown = colsToRot(xT, negYT, negZT);

  // 1. Head frame: origin = shMid, end = earMid | eyeMid | skull center.
  // Mirrors central/avatar_rig.py nose-only yaw framing (prevents sideways roll
  // when 7-joint MoveNet only provides joint 0 = nose).
  const jNose = get(J_NOSE);
  const jLe = get(J_L_EYE);
  const jRe = get(J_R_EYE);
  const jLa = get(J_L_EAR);
  const jRa = get(J_R_EAR);
  const noseOnly = (
    jNose !== null &&
    jLa === null && jRa === null &&
    jLe === null && jRe === null
  );

  let headEnd;
  let rHead;
  if (noseOnly) {
    const nd = vSub(jNose, shMid);
    const yProj = vDot(nd, yT);
    const hLenRef = restLen(BONE_HEAD, REF_HEAD_LEN);
    const headH = Math.max(0.12, Math.min(0.32, yProj >= 0.08 ? yProj : hLenRef));
    const fwdRaw = vSub(nd, vScale(yT, yProj));
    const fwdX = vDot(fwdRaw, xT);
    const fwdZ = vDot(fwdRaw, zT);
    const fwdN = Math.hypot(fwdX, fwdZ);
    if (fwdN > 0.03 && fwdZ > -0.02) {
      const maxYaw = 65.0 * (Math.PI / 180.0);
      const yawH = Math.max(-maxYaw, Math.min(maxYaw, Math.atan2(fwdX, Math.max(fwdZ, 0.03))));
      const cyH = Math.cos(yawH);
      const syH = Math.sin(yawH);
      const zH = vNormalize(vAdd(vScale(zT, cyH), vScale(xT, syH)), zT);
      const xH = vNormalize(vCross(yT, zH), xT);
      rHead = colsToRot(xH, yT, zH);
    } else {
      rHead = rTorso.slice();
    }
    headEnd = vAdd(shMid, vScale(yT, headH));
  } else {
    if (jLa !== null && jRa !== null) {
      headEnd = vMid(jLa, jRa);
    } else if (jLe !== null && jRe !== null) {
      headEnd = vMid(jLe, jRe);
    } else {
      const facePts = [];
      if (jNose !== null) facePts.push(jNose);
      if (jLe !== null) facePts.push(jLe);
      if (jRe !== null) facePts.push(jRe);
      if (jLa !== null) facePts.push(jLa);
      if (jRa !== null) facePts.push(jRa);
      if (facePts.length > 0) {
        let sx = 0, sy = 0, sz = 0;
        for (let i = 0; i < facePts.length; i++) {
          sx += facePts[i][0];
          sy += facePts[i][1];
          sz += facePts[i][2];
        }
        const inv = 1.0 / facePts.length;
        headEnd = [sx * inv, sy * inv, sz * inv];
      } else if (rest !== null) {
        headEnd = vAdd(
          shMid,
          restVecInLiveTorso(vSub(rest[BONE_HEAD].end, rest[BONE_HEAD].origin), rTorso)
        );
      } else {
        headEnd = vAdd(shMid, vScale(yT, REF_HEAD_LEN));
      }
    }

    const headDiff = vSub(headEnd, shMid);
    const headDiffLen = vNorm(headDiff);
    let yH;
    if (headDiffLen >= 0.02) {
      yH = [headDiff[0] / headDiffLen, headDiff[1] / headDiffLen, headDiff[2] / headDiffLen];
    } else {
      yH = [yT[0], yT[1], yT[2]];
      headEnd = vAdd(shMid, vScale(yT, restLen(BONE_HEAD, REF_HEAD_LEN)));
    }

    const rHSwing = rMul(shortestArcRotation(yT, yH, xT), rTorso);
    const swingX = rCol(rHSwing, 0);
    let hLeft = null;
    if (jLa !== null && jRa !== null && vNorm(vSub(jLa, jRa)) > 0.04) {
      hLeft = vSub(jLa, jRa);
    } else if (jLe !== null && jRe !== null && vNorm(vSub(jLe, jRe)) > 0.02) {
      hLeft = vSub(jLe, jRe);
    }

    let xH;
    if (hLeft !== null) {
      const d = vDot(hLeft, yH);
      const hlP = [hLeft[0] - d * yH[0], hLeft[1] - d * yH[1], hLeft[2] - d * yH[2]];
      const hlLen = vNorm(hlP);
      if (hlLen > 1e-4 && vDot(hlP, swingX) > 0.0) {
        xH = [hlP[0] / hlLen, hlP[1] / hlLen, hlP[2] / hlLen];
      } else {
        xH = orthoUnit(swingX, yH, xT);
      }
    } else {
      xH = orthoUnit(swingX, yH, xT);
    }
    const zH = vNormalize(vCross(xH, yH));
    rHead = colsToRot(xH, yH, zH);
  }

  const buildLimb = (bUpper, bLower, jRootIn, jMid, jEnd, sideSign, isArm) => {
    let jRoot = jRootIn;
    let l1, l2, pole, fbPole, defU, defL;
    if (isArm) {
      l1 = restLen(bUpper, REF_UPPER_ARM_LEN);
      l2 = restLen(bLower, REF_FOREARM_LEN);
      if (jRoot === null) {
        if (rest !== null) {
          jRoot = vAdd(
            hipMid,
            restVecInLiveTorso(vSub(rest[bUpper].origin, rest[BONE_TORSO].origin), rTorso)
          );
        } else {
          jRoot = vAdd(shMid, vScale(xT, sideSign * shHwRef));
        }
      }
      pole = vSub(vScale(xT, sideSign * 0.35), zT);
      fbPole = vScale(xT, sideSign);
      defU = vNormalize(vAdd(negYT, vScale(xT, sideSign * 0.25)));
      defL = vNormalize(vAdd(negYT, vScale(xT, sideSign * 0.20)));
    } else {
      l1 = restLen(bUpper, REF_THIGH_LEN);
      l2 = restLen(bLower, REF_SHIN_LEN);
      if (jRoot === null) {
        if (rest !== null) {
          jRoot = vAdd(
            hipMid,
            restVecInLiveTorso(vSub(rest[bUpper].origin, rest[BONE_TORSO].origin), rTorso)
          );
        } else {
          jRoot = vAdd(hipMid, vScale(xT, sideSign * hipHwRef));
        }
      }
      pole = zT;
      fbPole = vScale(xT, sideSign);
      defU = negYT;
      defL = negYT;
    }

    let pMid;
    let pEnd;
    if (jMid !== null && jEnd !== null) {
      pMid = jMid;
      pEnd = jEnd;
    } else if (jMid === null && jEnd !== null) {
      pMid = solveTwoBoneMid(jRoot, jEnd, l1, l2, pole, fbPole);
      pEnd = jEnd;
    } else if (jMid !== null && jEnd === null) {
      pMid = jMid;
      const dU = vNormalize(vSub(pMid, jRoot), defU, 1e-4);
      pEnd = vAdd(pMid, vScale(dU, l2));
    } else if (rest !== null) {
      pMid = vAdd(
        jRoot,
        restVecInLiveTorso(vSub(rest[bUpper].end, rest[bUpper].origin), rTorso)
      );
      pEnd = vAdd(
        pMid,
        restVecInLiveTorso(vSub(rest[bLower].end, rest[bLower].origin), rTorso)
      );
    } else {
      pMid = vAdd(jRoot, vScale(defU, l1));
      pEnd = vAdd(pMid, vScale(defL, l2));
    }

    const rUpper = swingLimbFrame(jRoot, pMid, rDown);
    const rLower = swingLimbFrame(pMid, pEnd, rUpper);
    return [
      [jRoot, pMid, rUpper],
      [pMid, pEnd, rLower],
    ];
  };

  const [lu, lf] = buildLimb(
    BONE_L_UPPER_ARM, BONE_L_FOREARM, jLs, get(J_L_ELBOW), get(J_L_WRIST), 1.0, true
  );
  const [ru, rf] = buildLimb(
    BONE_R_UPPER_ARM, BONE_R_FOREARM, jRs, get(J_R_ELBOW), get(J_R_WRIST), -1.0, true
  );
  const [lt, lsh] = buildLimb(
    BONE_L_THIGH, BONE_L_SHIN, jLh, get(J_L_KNEE), get(J_L_ANKLE), 1.0, false
  );
  const [rt, rsh] = buildLimb(
    BONE_R_THIGH, BONE_R_SHIN, jRh, get(J_R_KNEE), get(J_R_ANKLE), -1.0, false
  );

  const raw = [
    [hipMid, shMid, rTorso],
    [shMid, headEnd, rHead],
    lu, lf, ru, rf, lt, lsh, rt, rsh,
  ];
  return raw.map((entry, i) => makeBoneDict(i, entry[0], entry[1], entry[2]));
}

function writeIdentityMats(out, nBones) {
  for (let i = 0; i < nBones; i++) {
    const o = i * 16;
    out[o] = 1; out[o + 1] = 0; out[o + 2] = 0; out[o + 3] = 0;
    out[o + 4] = 0; out[o + 5] = 1; out[o + 6] = 0; out[o + 7] = 0;
    out[o + 8] = 0; out[o + 9] = 0; out[o + 10] = 1; out[o + 11] = 0;
    out[o + 12] = 0; out[o + 13] = 0; out[o + 14] = 0; out[o + 15] = 1;
  }
}

/**
 * Compute column-major `Float32Array(numBones * 16)` LBS skinning matrices
 * `M_b = T_live_b * inv(T_rest_b)`.
 *
 * Returns identity matrices when `restBones` or `liveJoints` is null/empty or
 * when `liveJoints` contains no valid torso anchor joint (5, 6, 11, 12).
 *
 * @param {Array<object>|null} restBones `meta.rest_bones` (row-major 3x3 `R`, `origin`, `end`)
 * @param {object|Array|Map|null} liveJoints COCO-17 joints (dict, array, or Map)
 * @param {Float32Array|null} [outMats=null] Optional pre-allocated destination (>= numBones * 16)
 * @param {object|number} [opts] Optional `{ minConf }` or numeric `minConf`
 * @returns {Float32Array}
 */
export function computeSkinningMatrices(restBones, liveJoints, outMats = null, opts = undefined) {
  const hasRest = Array.isArray(restBones) && restBones.length > 0;
  const nBones = hasRest ? restBones.length : NUM_BONES;
  const need = nBones * 16;
  const out = (outMats instanceof Float32Array && outMats.length >= need)
    ? outMats
    : new Float32Array(need);

  writeIdentityMats(out, nBones);
  if (!hasRest || liveJoints === null || liveJoints === undefined) {
    return out;
  }

  let minConf = DEFAULT_MIN_CONF;
  if (typeof opts === 'number' && Number.isFinite(opts)) {
    minConf = opts;
  } else if (opts && typeof opts === 'object' && Number.isFinite(opts.minConf)) {
    minConf = opts.minConf;
  }

  const jmap = normalizeJoints(liveJoints, minConf);
  const hasAnchor =
    jmap.has(J_L_SHOULDER) ||
    jmap.has(J_R_SHOULDER) ||
    jmap.has(J_L_HIP) ||
    jmap.has(J_R_HIP);
  if (!hasAnchor) {
    return out;
  }

  const parsedRest = parseRestBones(restBones);
  const liveBones = buildBoneFramesFromMap(jmap, parsedRest);
  const count = Math.min(nBones, liveBones.length);

  for (let i = 0; i < count; i++) {
    const rb = restBones[i];
    const lb = liveBones[i];
    if (!rb || !rb.origin || rb.origin.length < 3) continue;
    const rR = parsedRest ? parsedRest[i].R : flattenRowMajor3x3(rb.R);
    if (!rR) continue;
    const oR = parsedRest
      ? parsedRest[i].origin
      : [Number(rb.origin[0]), Number(rb.origin[1]), Number(rb.origin[2])];
    const rL = lb.R;
    const oL = lb.origin;

    const rM = rMulRT(rL, rR);
    const rMoR = rMulVec(rM, oR);
    const tx = oL[0] - rMoR[0];
    const ty = oL[1] - rMoR[1];
    const tz = oL[2] - rMoR[2];

    // Write row-major (rM, t) into column-major WebGL2 mat4 slot.
    const o = i * 16;
    out[o] = rM[0];      out[o + 4] = rM[1];  out[o + 8] = rM[2];   out[o + 12] = tx;
    out[o + 1] = rM[3];  out[o + 5] = rM[4];  out[o + 9] = rM[5];   out[o + 13] = ty;
    out[o + 2] = rM[6];  out[o + 6] = rM[7];  out[o + 10] = rM[8];  out[o + 14] = tz;
    out[o + 3] = 0;      out[o + 7] = 0;      out[o + 11] = 0;      out[o + 15] = 1;
  }
  return out;
}

function oneEuroAlpha(cutoffHz, dtSec) {
  const tau = 1.0 / (2.0 * Math.PI * Math.max(cutoffHz, 1e-3));
  return 1.0 / (1.0 + tau / dtSec);
}

/**
 * Create a lightweight velocity-adaptive (One-Euro) per-joint pose smoother.
 * Gently damps sub-centimetre tracking jitter while snapping cleanly with
 * near-zero lag on fast motion or playback loop discontinuities.
 *
 * Keep `enabled: false` (or pass `{ frameLocked: true }` to `update`) in
 * `Hybrid Fill` mode so the 3DGS avatar stays locked to the exact live frame.
 */
export function createPoseSmoother({
  enabled = true,
  minCutoffHz = 2.5,
  beta = 16.0,
  dCutoffHz = 1.5,
  snapDistM = 0.25,
  maxDtSec = 0.25,
  minConf = DEFAULT_MIN_CONF,
} = {}) {
  let isOn = Boolean(enabled);
  const state = new Map(); // jid -> { x, y, z, dx, dy, dz }

  return {
    isEnabled() {
      return isOn;
    },
    setEnabled(next) {
      isOn = Boolean(next);
      if (!isOn) state.clear();
    },
    reset() {
      state.clear();
    },
    update(liveJoints, dtSec = 0, opts = {}) {
      if (!liveJoints) {
        state.clear();
        return liveJoints;
      }
      const bypass = !isOn || Boolean(opts && (opts.frameLocked || opts.bypass));
      if (bypass) {
        return liveJoints;
      }
      const jmap = normalizeJoints(liveJoints, minConf);
      const validDt = Number.isFinite(dtSec) && dtSec > 1e-4 && dtSec <= maxDtSec;
      const out = {};
      const seen = new Set();

      for (const [jid, entry] of jmap.entries()) {
        seen.add(jid);
        const [x, y, z] = entry.pos;
        const prev = state.get(jid);
        if (!prev || !validDt) {
          state.set(jid, { x, y, z, dx: 0, dy: 0, dz: 0 });
          out[String(jid)] = [x, y, z, entry.conf];
          continue;
        }
        const ex = x - prev.x;
        const ey = y - prev.y;
        const ez = z - prev.z;
        const dist = Math.hypot(ex, ey, ez);
        if (dist >= snapDistM) {
          state.set(jid, { x, y, z, dx: 0, dy: 0, dz: 0 });
          out[String(jid)] = [x, y, z, entry.conf];
          continue;
        }

        const invDt = 1.0 / dtSec;
        const rdx = ex * invDt;
        const rdy = ey * invDt;
        const rdz = ez * invDt;
        const aD = oneEuroAlpha(dCutoffHz, dtSec);
        const dx = prev.dx + aD * (rdx - prev.dx);
        const dy = prev.dy + aD * (rdy - prev.dy);
        const dz = prev.dz + aD * (rdz - prev.dz);
        const speed = Math.hypot(dx, dy, dz);
        const cutoff = minCutoffHz + beta * speed;
        const a = oneEuroAlpha(cutoff, dtSec);

        const fx = prev.x + a * ex;
        const fy = prev.y + a * ey;
        const fz = prev.z + a * ez;
        prev.x = fx;
        prev.y = fy;
        prev.z = fz;
        prev.dx = dx;
        prev.dy = dy;
        prev.dz = dz;
        out[String(jid)] = [fx, fy, fz, entry.conf];
      }

      for (const jid of Array.from(state.keys())) {
        if (!seen.has(jid)) state.delete(jid);
      }
      return out;
    },
  };
}
