// Zero-dependency 3D vector, quaternion, and column-major matrix math helpers for WebGL2.
// Vectors are 3-element arrays [x, y, z] (any array-like of length >= 3 is accepted).
// Quaternions are [x, y, z, w].
// Matrices are column-major Float32Array(16) (mat4) or Float32Array(9) (mat3).

const EPS = 1e-12;

export function clamp(x, lo, hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}

export function v3Add(a, b) {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

export function v3Sub(a, b) {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function v3Scale(a, s) {
  return [a[0] * s, a[1] * s, a[2] * s];
}

export function v3Dot(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function v3Cross(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function v3Len(a) {
  return Math.hypot(a[0], a[1], a[2]);
}

export function v3Norm(a, fallback = [0, 0, 0]) {
  const len = Math.hypot(a[0], a[1], a[2]);
  if (len <= EPS) return [fallback[0], fallback[1], fallback[2]];
  const inv = 1 / len;
  return [a[0] * inv, a[1] * inv, a[2] * inv];
}

export function v3Lerp(a, b, t) {
  return [
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
    a[2] + (b[2] - a[2]) * t,
  ];
}

export function v3IsFinite(a) {
  return Boolean(a) && Number.isFinite(a[0]) && Number.isFinite(a[1]) && Number.isFinite(a[2]);
}

export function m4Identity() {
  const out = new Float32Array(16);
  out[0] = 1;
  out[5] = 1;
  out[10] = 1;
  out[15] = 1;
  return out;
}

export function m4Clone(m) {
  return new Float32Array(m);
}

export function m4Translate(tx, ty, tz) {
  const out = m4Identity();
  out[12] = tx;
  out[13] = ty;
  out[14] = tz;
  return out;
}

export function m4Scale(sx, sy = sx, sz = sx) {
  const out = new Float32Array(16);
  out[0] = sx;
  out[5] = sy;
  out[10] = sz;
  out[15] = 1;
  return out;
}

export function m4FromYawXZ(yawRad, x = 0, z = 0, y = 0) {
  const c = Math.cos(yawRad);
  const s = Math.sin(yawRad);
  const out = m4Identity();
  // Right-handed rotation about +Y: x' = c*x + s*z, z' = -s*x + c*z
  out[0] = c;
  out[2] = -s;
  out[8] = s;
  out[10] = c;
  out[12] = x;
  out[13] = y;
  out[14] = z;
  return out;
}

export function m4Mul(a, b) {
  const out = new Float32Array(16);
  const a00 = a[0], a10 = a[1], a20 = a[2], a30 = a[3];
  const a01 = a[4], a11 = a[5], a21 = a[6], a31 = a[7];
  const a02 = a[8], a12 = a[9], a22 = a[10], a32 = a[11];
  const a03 = a[12], a13 = a[13], a23 = a[14], a33 = a[15];

  for (let col = 0; col < 4; col++) {
    const o = col * 4;
    const b0 = b[o];
    const b1 = b[o + 1];
    const b2 = b[o + 2];
    const b3 = b[o + 3];
    out[o] = a00 * b0 + a01 * b1 + a02 * b2 + a03 * b3;
    out[o + 1] = a10 * b0 + a11 * b1 + a12 * b2 + a13 * b3;
    out[o + 2] = a20 * b0 + a21 * b1 + a22 * b2 + a23 * b3;
    out[o + 3] = a30 * b0 + a31 * b1 + a32 * b2 + a33 * b3;
  }
  return out;
}

export function m4Perspective(fovYRad, aspect, near, far) {
  const out = new Float32Array(16);
  const safeAspect = Math.abs(aspect) > EPS ? aspect : 1;
  const f = 1 / Math.tan(fovYRad * 0.5);
  const nf = 1 / (near - far);
  out[0] = f / safeAspect;
  out[5] = f;
  out[10] = (far + near) * nf;
  out[11] = -1;
  out[14] = 2 * far * near * nf;
  return out;
}

export function m4LookAt(eye, target, up) {
  let zx = eye[0] - target[0];
  let zy = eye[1] - target[1];
  let zz = eye[2] - target[2];
  const zLen = Math.hypot(zx, zy, zz);
  if (zLen <= EPS) {
    zx = 0;
    zy = 0;
    zz = 1;
  } else {
    const inv = 1 / zLen;
    zx *= inv;
    zy *= inv;
    zz *= inv;
  }

  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  let xLen = Math.hypot(xx, xy, xz);
  if (xLen <= EPS) {
    const fx = Math.abs(zy) < 0.9 ? 0 : 1;
    const fy = Math.abs(zy) < 0.9 ? 1 : 0;
    const fz = 0;
    xx = fy * zz - fz * zy;
    xy = fz * zx - fx * zz;
    xz = fx * zy - fy * zx;
    xLen = Math.hypot(xx, xy, xz);
  }
  const xInv = 1 / xLen;
  xx *= xInv;
  xy *= xInv;
  xz *= xInv;

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  const out = new Float32Array(16);
  out[0] = xx; out[1] = yx; out[2] = zx; out[3] = 0;
  out[4] = xy; out[5] = yy; out[6] = zy; out[7] = 0;
  out[8] = xz; out[9] = yz; out[10] = zz; out[11] = 0;
  out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  out[15] = 1;
  return out;
}

/** Flatten either a 3x3 nested array or a 9-element row-major array into length-9 array. */
export function flattenR9(R) {
  if (!R) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
  if (Array.isArray(R[0])) {
    return [
      R[0][0], R[0][1], R[0][2],
      R[1][0], R[1][1], R[1][2],
      R[2][0], R[2][1], R[2][2],
    ];
  }
  return R;
}

export function m4FromRtRowMajor(R, t3 = [0, 0, 0]) {
  const R9 = flattenR9(R);
  const out = new Float32Array(16);
  out[0] = R9[0]; out[1] = R9[3]; out[2] = R9[6]; out[3] = 0;
  out[4] = R9[1]; out[5] = R9[4]; out[6] = R9[7]; out[7] = 0;
  out[8] = R9[2]; out[9] = R9[5]; out[10] = R9[8]; out[11] = 0;
  out[12] = t3[0]; out[13] = t3[1]; out[14] = t3[2]; out[15] = 1;
  return out;
}

export function m4ToRtRowMajor(m) {
  return {
    R: [
      m[0], m[4], m[8],
      m[1], m[5], m[9],
      m[2], m[6], m[10],
    ],
    t: [m[12], m[13], m[14]],
  };
}

export function m4TransformPoint(m, p) {
  const x = p[0], y = p[1], z = p[2];
  const rx = m[0] * x + m[4] * y + m[8] * z + m[12];
  const ry = m[1] * x + m[5] * y + m[9] * z + m[13];
  const rz = m[2] * x + m[6] * y + m[10] * z + m[14];
  const rw = m[3] * x + m[7] * y + m[11] * z + m[15];
  if (rw !== 1 && Math.abs(rw) > EPS) {
    const inv = 1 / rw;
    return [rx * inv, ry * inv, rz * inv];
  }
  return [rx, ry, rz];
}

export function m4TransformDir(m, d) {
  const x = d[0], y = d[1], z = d[2];
  return [
    m[0] * x + m[4] * y + m[8] * z,
    m[1] * x + m[5] * y + m[9] * z,
    m[2] * x + m[6] * y + m[10] * z,
  ];
}

export function m4InvertRigid(m) {
  const r00 = m[0], r10 = m[1], r20 = m[2];
  const r01 = m[4], r11 = m[5], r21 = m[6];
  const r02 = m[8], r12 = m[9], r22 = m[10];
  const tx = m[12], ty = m[13], tz = m[14];

  const out = new Float32Array(16);
  out[0] = r00; out[1] = r01; out[2] = r02; out[3] = 0;
  out[4] = r10; out[5] = r11; out[6] = r12; out[7] = 0;
  out[8] = r20; out[9] = r21; out[10] = r22; out[11] = 0;
  out[12] = -(r00 * tx + r10 * ty + r20 * tz);
  out[13] = -(r01 * tx + r11 * ty + r21 * tz);
  out[14] = -(r02 * tx + r12 * ty + r22 * tz);
  out[15] = 1;
  return out;
}

export function m4Invert(a) {
  const a00 = a[0], a01 = a[1], a02 = a[2], a03 = a[3];
  const a10 = a[4], a11 = a[5], a12 = a[6], a13 = a[7];
  const a20 = a[8], a21 = a[9], a22 = a[10], a23 = a[11];
  const a30 = a[12], a31 = a[13], a32 = a[14], a33 = a[15];

  const b00 = a00 * a11 - a01 * a10;
  const b01 = a00 * a12 - a02 * a10;
  const b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11;
  const b04 = a01 * a13 - a03 * a11;
  const b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30;
  const b07 = a20 * a32 - a22 * a30;
  const b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31;
  const b10 = a21 * a33 - a23 * a31;
  const b11 = a22 * a33 - a23 * a32;

  const det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (Math.abs(det) <= 1e-18) return null;
  const inv = 1 / det;
  const out = new Float32Array(16);
  out[0] = (a11 * b11 - a12 * b10 + a13 * b09) * inv;
  out[1] = (a02 * b10 - a01 * b11 - a03 * b09) * inv;
  out[2] = (a31 * b05 - a32 * b04 + a33 * b03) * inv;
  out[3] = (a22 * b04 - a21 * b05 - a23 * b03) * inv;
  out[4] = (a12 * b08 - a10 * b11 - a13 * b07) * inv;
  out[5] = (a00 * b11 - a02 * b08 + a03 * b07) * inv;
  out[6] = (a32 * b02 - a30 * b05 - a33 * b01) * inv;
  out[7] = (a20 * b05 - a22 * b02 + a23 * b01) * inv;
  out[8] = (a10 * b10 - a11 * b08 + a13 * b06) * inv;
  out[9] = (a01 * b08 - a00 * b10 - a03 * b06) * inv;
  out[10] = (a30 * b04 - a31 * b02 + a33 * b00) * inv;
  out[11] = (a21 * b02 - a20 * b04 - a23 * b00) * inv;
  out[12] = (a11 * b07 - a10 * b09 - a12 * b06) * inv;
  out[13] = (a00 * b09 - a01 * b07 + a02 * b06) * inv;
  out[14] = (a31 * b01 - a30 * b03 - a32 * b00) * inv;
  out[15] = (a20 * b03 - a21 * b01 + a22 * b00) * inv;
  return out;
}

export function m3Identity() {
  const out = new Float32Array(9);
  out[0] = 1; out[4] = 1; out[8] = 1;
  return out;
}

export function m3FromRowMajor(R) {
  const R9 = flattenR9(R);
  const out = new Float32Array(9);
  out[0] = R9[0]; out[1] = R9[3]; out[2] = R9[6];
  out[3] = R9[1]; out[4] = R9[4]; out[5] = R9[7];
  out[6] = R9[2]; out[7] = R9[5]; out[8] = R9[8];
  return out;
}

export function m3FromM4(m) {
  const out = new Float32Array(9);
  out[0] = m[0]; out[1] = m[1]; out[2] = m[2];
  out[3] = m[4]; out[4] = m[5]; out[5] = m[6];
  out[6] = m[8]; out[7] = m[9]; out[8] = m[10];
  return out;
}

export function quatNormalize(q) {
  const len = Math.hypot(q[0], q[1], q[2], q[3]);
  if (len <= EPS) return [0, 0, 0, 1];
  const inv = 1 / len;
  return [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv];
}

export function quatMul(a, b) {
  const ax = a[0], ay = a[1], az = a[2], aw = a[3];
  const bx = b[0], by = b[1], bz = b[2], bw = b[3];
  return [
    ax * bw + aw * bx + ay * bz - az * by,
    ay * bw + aw * by + az * bx - ax * bz,
    az * bw + aw * bz + ax * by - ay * bx,
    aw * bw - ax * bx - ay * by - az * bz,
  ];
}

export function quatFromUnitVectors(from, to) {
  const f = v3Norm(from, [0, 1, 0]);
  const t = v3Norm(to, [0, 1, 0]);
  const r = v3Dot(f, t) + 1;
  if (r < 1e-6) {
    if (Math.abs(f[0]) > Math.abs(f[2])) {
      return quatNormalize([-f[1], f[0], 0, 0]);
    }
    return quatNormalize([0, -f[2], f[1], 0]);
  }
  const c = v3Cross(f, t);
  return quatNormalize([c[0], c[1], c[2], r]);
}

export function quatFromM4(m) {
  const m11 = m[0], m12 = m[4], m13 = m[8];
  const m21 = m[1], m22 = m[5], m23 = m[9];
  const m31 = m[2], m32 = m[6], m33 = m[10];
  const trace = m11 + m22 + m33;
  let x, y, z, w;
  if (trace > 0) {
    const s = 0.5 / Math.sqrt(trace + 1.0);
    w = 0.25 / s;
    x = (m32 - m23) * s;
    y = (m13 - m31) * s;
    z = (m21 - m12) * s;
  } else if (m11 > m22 && m11 > m33) {
    const s = 2.0 * Math.sqrt(1.0 + m11 - m22 - m33);
    w = (m32 - m23) / s;
    x = 0.25 * s;
    y = (m12 + m21) / s;
    z = (m13 + m31) / s;
  } else if (m22 > m33) {
    const s = 2.0 * Math.sqrt(1.0 + m22 - m11 - m33);
    w = (m13 - m31) / s;
    x = (m12 + m21) / s;
    y = 0.25 * s;
    z = (m23 + m32) / s;
  } else {
    const s = 2.0 * Math.sqrt(1.0 + m33 - m11 - m22);
    w = (m21 - m12) / s;
    x = (m13 + m31) / s;
    y = (m23 + m32) / s;
    z = 0.25 * s;
  }
  return quatNormalize([x, y, z, w]);
}

export function m4FromQuatTranslation(q, t = [0, 0, 0]) {
  const [x, y, z, w] = quatNormalize(q);
  const x2 = x + x, y2 = y + y, z2 = z + z;
  const xx = x * x2, xy = x * y2, xz = x * z2;
  const yy = y * y2, yz = y * z2, zz = z * z2;
  const wx = w * x2, wy = w * y2, wz = w * z2;
  const out = new Float32Array(16);
  out[0] = 1 - (yy + zz); out[1] = xy + wz;       out[2] = xz - wy;       out[3] = 0;
  out[4] = xy - wz;       out[5] = 1 - (xx + zz); out[6] = yz + wx;       out[7] = 0;
  out[8] = xz + wy;       out[9] = yz - wx;       out[10] = 1 - (xx + yy); out[11] = 0;
  out[12] = t[0];         out[13] = t[1];         out[14] = t[2];         out[15] = 1;
  return out;
}

// Optical (+X right, +Y down, +Z forward) <-> View (+X right, +Y up, -Z forward).
// Self-inverse (F * F = I).
export const OPTICAL_TO_VIEW_M4 = new Float32Array([
  1, 0, 0, 0,
  0, -1, 0, 0,
  0, 0, -1, 0,
  0, 0, 0, 1,
]);

/** Convert a crypt-capture view->world rig pose ({R, t} or null) to depth-optical->world mat4. */
export function composeDepthToWorld(rig, captureMat = null) {
  const mRig = rig ? m4FromRtRowMajor(rig.R, rig.t) : m4Identity();
  const d2c = m4Mul(mRig, OPTICAL_TO_VIEW_M4);
  return captureMat ? m4Mul(captureMat, d2c) : d2c;
}

/** Compose grid-optical -> depth-optical (CEXT) -> view -> rig -> captureMat. */
export function composeGridToWorld(extrinsic, rig, captureMat = null) {
  const d2w = composeDepthToWorld(rig, captureMat);
  if (!extrinsic) return d2w;
  return m4Mul(d2w, m4FromRtRowMajor(extrinsic.R, extrinsic.t));
}

/** Convert a depth-optical->world {R, t} (row-major) into a crypt-capture view->world {R, t}. */
export function depthToWorldToViewRig(R, t) {
  const d2w = m4FromRtRowMajor(R, t);
  return m4ToRtRowMajor(m4Mul(d2w, OPTICAL_TO_VIEW_M4));
}

/**
 * Parse a camera roll mode into `'auto'`, a CW quarter-turn in `{0, 90, 180, 270}`,
 * or `null` if invalid. Matches `node/camera_modes.py:parse_rotation_mode`.
 */
export function parseRotationMode(val) {
  if (val === null || val === undefined || typeof val === 'boolean') return null;
  if (typeof val === 'string') {
    const s = val.trim().toLowerCase();
    if (!s) return null;
    if (s === 'auto') return 'auto';
    if (!/^[+-]?\d+$/.test(s)) return null;
    const n = Number(s);
    if (!Number.isSafeInteger(n) || n % 90 !== 0) return null;
    return ((n % 360) + 360) % 360;
  }
  if (typeof val === 'number' && Number.isSafeInteger(val) && val % 90 === 0) {
    return ((val % 360) + 360) % 360;
  }
  return null;
}

/** Normalize a CW 2D-image roll angle to `0 | 90 | 180 | 270` (invalid -> `0`). */
export function normalizeRotationCw(deg) {
  const mode = parseRotationMode(deg);
  return typeof mode === 'number' ? mode : 0;
}

/**
 * Nearest CW quarter-turn (0/90/180/270) that makes a raw view-frame gravity
 * vector point down `(0, -1, 0)`. Returns `null` when gravity is missing or
 * nearly parallel to the optical axis (`hypot(gx, gy) < minXy`).
 */
export function rotationFromGravityView(g, minXy = 0.25) {
  if (!v3IsFinite(g)) return null;
  const len = Math.hypot(g[0], g[1], g[2]);
  if (len <= 1e-6) return null;
  const gx = g[0] / len;
  const gyOpt = -g[1] / len;
  if (Math.hypot(gx, gyOpt) < minXy) return null;
  const q = Math.round(((Math.atan2(gx, gyOpt) * 180) / Math.PI) / 90);
  return (((q % 4) + 4) % 4) * 90;
}

/** Nominal raw view-frame gravity (down) vector for a camera needing `rotCw` CW roll. */
export function gravityViewForRotation(rotCw) {
  const r = normalizeRotationCw(rotCw);
  if (r === 90) return [1, 0, 0];
  if (r === 180) return [0, 1, 0];
  if (r === 270) return [-1, 0, 0];
  return [0, -1, 0];
}

/**
 * View-frame rigid pose `R_z(-rotCw)` that rolls an uncalibrated camera upright
 * while keeping `-Z` forward. Returns `null` for `0`.
 */
export function rollPoseForRotation(rotCw) {
  const r = normalizeRotationCw(rotCw);
  if (r === 90) return { R: [0, 1, 0, -1, 0, 0, 0, 0, 1], t: [0, 0, 0] };
  if (r === 180) return { R: [-1, 0, 0, 0, -1, 0, 0, 0, 1], t: [0, 0, 0] };
  if (r === 270) return { R: [0, -1, 0, 1, 0, 0, 0, 0, 1], t: [0, 0, 0] };
  return null;
}

/**
 * Resolve raw view-frame gravity with an optional manual rotation override.
 * Keeps normalized IMU gravity when it agrees within `maxDisagreeDeg` so true
 * pitch and fine roll are preserved; otherwise returns the nominal vector.
 */
export function effectiveGravityView(gView, manualRot = null, maxDisagreeDeg = 55) {
  const hasG = v3IsFinite(gView) && v3Len(gView) > 1e-6;
  const gn = hasG ? v3Norm(gView, [0, -1, 0]) : null;
  const mode = parseRotationMode(manualRot);
  if (mode === null || mode === 'auto') return gn;
  const expected = gravityViewForRotation(mode);
  if (!gn) return expected;
  const minDot = Math.cos((maxDisagreeDeg * Math.PI) / 180);
  return v3Dot(gn, expected) >= minDot ? gn : expected;
}
