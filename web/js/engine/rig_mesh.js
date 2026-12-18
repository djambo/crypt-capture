// Procedural 1:1 Azure Kinect DK hardware, studio tripods, daisy-chained 3.5 mm
// sync & USB-C cables, and Brown-Conrady curved frustum geometry for 1..N sensors.
// Zero external dependencies; imports only ./math3d.js and ./palette.js.
//
// All output meshes are in world space (meters, right-handed, Y-up, floor y = 0)
// with counter-clockwise (CCW) outward-facing triangle winding.
//
// MeshData vertex layout (strideFloats = 12):
//   [px, py, pz, nx, ny, nz, r, g, b, metallic, roughness, emissive]
//   r, g, b in sRGB [0..1], metallic [0..1], roughness [0.04..1], emissive [0..2].

import {
  flattenR9,
  m4ToRtRowMajor,
  v3Add,
  v3Sub,
  v3Scale,
  v3Dot,
  v3Cross,
  v3IsFinite,
  v3Len,
  v3Norm,
  v3Lerp,
} from './math3d.js';
import { getSensorStyle } from './palette.js';

export const RIG_STRIDE_FLOATS = 12;
export const TRIPOD_MIN_HEIGHT_M = 0.35;
export const TRIPOD_MAX_HEIGHT_M = 2.4;
export const TRIPOD_MIN_UP_DOT = 0.35;

const STRIDE_FLOATS = RIG_STRIDE_FLOATS;
const TWO_PI = Math.PI * 2;
const EPS = 1e-12;
const DEFAULT_DEPTH_TILT_DEG = 6.0;
const MAX_FRUSTUM_RAY_RADIUS = 6.0;
const REAR_PLATE_Z = 0.1202;
const REAR_IO_Y = -0.0032;
const SYNC_IN_X = 0.021;
const SYNC_OUT_X = 0.037;
const DEFAULT_D2W_R = [1, 0, 0, 0, -1, 0, 0, 0, -1];

// Exact Azure Kinect DK shell dimensions (meters): 103 mm W x 39 mm H x 126 mm D.
const DK_W = 0.103;
const DK_H = 0.039;
const DK_D = 0.126;
const DK_CX = 0.012; // D0 at x = 0, PV0 at x ~ +0.0319 inside [-0.0395, +0.0635]
const DK_Z_FRONT = -0.002; // Frontmost white bezel lip; D0 optical center is (0, 0, 0)
const DK_Z_BACK = DK_Z_FRONT + DK_D; // +0.124 m
const DK_CORNER_R = 0.0068;

// Shared PBR material presets (sRGB albedo).
const MAT = {
  whiteShell: { color: [0.845, 0.86, 0.882], metallic: 0.16, roughness: 0.36, emissive: 0 },
  whiteBevel: { color: [0.885, 0.898, 0.918], metallic: 0.22, roughness: 0.30, emissive: 0 },
  seamDark: { color: [0.11, 0.12, 0.14], metallic: 0.25, roughness: 0.58, emissive: 0 },
  visorGlass: { color: [0.035, 0.042, 0.052], metallic: 0.08, roughness: 0.07, emissive: 0 },
  visorGasket: { color: [0.09, 0.10, 0.115], metallic: 0.20, roughness: 0.48, emissive: 0 },
  lensBezel: { color: [0.24, 0.265, 0.305], metallic: 0.80, roughness: 0.25, emissive: 0 },
  lensBarrel: { color: [0.04, 0.046, 0.056], metallic: 0.32, roughness: 0.56, emissive: 0 },
  lensRetainer: { color: [0.38, 0.41, 0.46], metallic: 0.86, roughness: 0.22, emissive: 0 },
  tofGlass: { color: [0.06, 0.14, 0.19], metallic: 0.28, roughness: 0.05, emissive: 0 },
  rgbGlass: { color: [0.07, 0.15, 0.165], metallic: 0.26, roughness: 0.05, emissive: 0 },
  vcselWindow: { color: [0.088, 0.036, 0.046], metallic: 0.14, roughness: 0.09, emissive: 0 },
  micSeam: { color: [0.56, 0.59, 0.63], metallic: 0.22, roughness: 0.46, emissive: 0 },
  micRim: { color: [0.52, 0.55, 0.59], metallic: 0.30, roughness: 0.42, emissive: 0 },
  micHole: { color: [0.055, 0.062, 0.075], metallic: 0.10, roughness: 0.88, emissive: 0 },
  ventSlot: { color: [0.095, 0.105, 0.12], metallic: 0.15, roughness: 0.78, emissive: 0 },
  rearPlate: { color: [0.145, 0.158, 0.178], metallic: 0.24, roughness: 0.52, emissive: 0 },
  bottomPlate: { color: [0.155, 0.168, 0.188], metallic: 0.35, roughness: 0.46, emissive: 0 },
  standGraphite: { color: [0.17, 0.185, 0.208], metallic: 0.54, roughness: 0.38, emissive: 0 },
  nickel: { color: [0.66, 0.685, 0.72], metallic: 0.90, roughness: 0.22, emissive: 0 },
  brassTip: { color: [0.74, 0.60, 0.34], metallic: 0.88, roughness: 0.24, emissive: 0 },
  portCavity: { color: [0.03, 0.034, 0.04], metallic: 0.15, roughness: 0.82, emissive: 0 },
  plugBody: { color: [0.125, 0.138, 0.155], metallic: 0.18, roughness: 0.55, emissive: 0 },
  plugBoot: { color: [0.105, 0.116, 0.132], metallic: 0.05, roughness: 0.74, emissive: 0 },

  // Tripod materials (deliberately lifted above pure black for dark basalt stage).
  tripodTube: { color: [0.185, 0.20, 0.225], metallic: 0.62, roughness: 0.36, emissive: 0 },
  tripodCast: { color: [0.145, 0.158, 0.18], metallic: 0.46, roughness: 0.44, emissive: 0 },
  gunmetal: { color: [0.38, 0.41, 0.45], metallic: 0.85, roughness: 0.26, emissive: 0 },
  ballChrome: { color: [0.31, 0.34, 0.385], metallic: 0.90, roughness: 0.18, emissive: 0 },
  rubber: { color: [0.125, 0.135, 0.15], metallic: 0.04, roughness: 0.78, emissive: 0 },

  // Cables.
  syncCable: { color: [0.145, 0.16, 0.18], metallic: 0.04, roughness: 0.72, emissive: 0 },
  usbCable: { color: [0.12, 0.132, 0.15], metallic: 0.04, roughness: 0.68, emissive: 0 },
  floorGrommet: { color: [0.16, 0.175, 0.20], metallic: 0.42, roughness: 0.48, emissive: 0 },
};

function clamp(x, lo, hi) {
  return x < lo ? lo : x > hi ? hi : x;
}

function smoothstep(e0, e1, x) {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

// Float64 rigid transform helper (row-major 3x3 R + 3-vec t).
function makeFrame(R, t) {
  return { R, t };
}

function applyFramePoint(frame, p) {
  if (!frame) return [p[0], p[1], p[2]];
  const R = frame.R;
  const t = frame.t;
  const x = p[0], y = p[1], z = p[2];
  return [
    R[0] * x + R[1] * y + R[2] * z + t[0],
    R[3] * x + R[4] * y + R[5] * z + t[1],
    R[6] * x + R[7] * y + R[8] * z + t[2],
  ];
}

function applyFrameDir(frame, d) {
  if (!frame) return [d[0], d[1], d[2]];
  const R = frame.R;
  const x = d[0], y = d[1], z = d[2];
  return [
    R[0] * x + R[1] * y + R[2] * z,
    R[3] * x + R[4] * y + R[5] * z,
    R[6] * x + R[7] * y + R[8] * z,
  ];
}

function applyInverseFrameDir(frame, d) {
  const R = frame.R;
  const x = d[0], y = d[1], z = d[2];
  return [
    R[0] * x + R[3] * y + R[6] * z,
    R[1] * x + R[4] * y + R[7] * z,
    R[2] * x + R[5] * y + R[8] * z,
  ];
}

function emptyMeshData() {
  return {
    vertices: new Float32Array(0),
    indices: new Uint32Array(0),
    strideFloats: STRIDE_FLOATS,
  };
}

// Validate and (only when needed) re-orthonormalize a row-major 3x3 R + 3-vec t.
// Already-orthonormal matrices are kept verbatim to preserve exact demo output.
function sanitizeFrame(rawR, rawT, fallbackR = DEFAULT_D2W_R) {
  let valid = true;
  let t;
  if (rawT && rawT.length >= 3 && v3IsFinite(rawT)) {
    t = [rawT[0], rawT[1], rawT[2]];
  } else {
    t = [0, 0, 0];
    valid = false;
  }

  let R = null;
  if (rawR) {
    const flat = flattenR9(rawR);
    if (flat && flat.length >= 9) {
      let allFinite = true;
      for (let i = 0; i < 9; i++) {
        if (!Number.isFinite(flat[i])) {
          allFinite = false;
          break;
        }
      }
      if (allFinite) {
        const c0 = [flat[0], flat[3], flat[6]];
        const c1 = [flat[1], flat[4], flat[7]];
        const c2 = [flat[2], flat[5], flat[8]];
        const l0 = v3Len(c0);
        const l1 = v3Len(c1);
        const l2 = v3Len(c2);
        const d01 = Math.abs(v3Dot(c0, c1));
        const d02 = Math.abs(v3Dot(c0, c2));
        const d12 = Math.abs(v3Dot(c1, c2));
        const det = v3Dot(c0, v3Cross(c1, c2));
        if (
          Math.abs(l0 - 1) < 1e-4 &&
          Math.abs(l1 - 1) < 1e-4 &&
          Math.abs(l2 - 1) < 1e-4 &&
          d01 < 1e-4 &&
          d02 < 1e-4 &&
          d12 < 1e-4 &&
          det > 0.999
        ) {
          R = [
            flat[0], flat[1], flat[2],
            flat[3], flat[4], flat[5],
            flat[6], flat[7], flat[8],
          ];
        } else if (l0 > 1e-5 && l1 > 1e-5 && det > 1e-4) {
          const x = v3Scale(c0, 1 / l0);
          const yRaw = v3Sub(c1, v3Scale(x, v3Dot(c1, x)));
          const yl = v3Len(yRaw);
          if (yl > 1e-5) {
            const y = v3Scale(yRaw, 1 / yl);
            const z = v3Cross(x, y);
            R = [
              x[0], y[0], z[0],
              x[1], y[1], z[1],
              x[2], y[2], z[2],
            ];
          }
        }
      }
    }
  }

  if (!R) {
    R = fallbackR.slice();
    valid = false;
  }
  return { frame: makeFrame(R, t), valid };
}

function parsePoseToFrame(pose, fallbackR = DEFAULT_D2W_R) {
  if (!pose) return { frame: makeFrame(fallbackR.slice(), [0, 0, 0]), valid: false };
  if ((Array.isArray(pose) || ArrayBuffer.isView(pose)) && pose.length === 16) {
    const rt = m4ToRtRowMajor(pose);
    return sanitizeFrame(rt.R, rt.t, fallbackR);
  }
  if (typeof pose === 'object') {
    if (pose.R !== undefined || pose.t !== undefined) {
      return sanitizeFrame(pose.R, pose.t ?? [0, 0, 0], fallbackR);
    }
    if (pose.depth_to_world_R !== undefined || pose.depth_to_world_t_m !== undefined) {
      return sanitizeFrame(pose.depth_to_world_R, pose.depth_to_world_t_m, fallbackR);
    }
  }
  return { frame: makeFrame(fallbackR.slice(), [0, 0, 0]), valid: false };
}

// Derive housing-to-world frame (+X right, +Y up, +Z back) from depth-optical-to-world
// (+X right, +Y down, +Z forward, tilted downward by internalDepthTiltDeg inside the shell).
function deriveHousingFrame(dFrame, tiltDeg = DEFAULT_DEPTH_TILT_DEG) {
  const deg = Number.isFinite(tiltDeg) ? tiltDeg : DEFAULT_DEPTH_TILT_DEG;
  const th = (deg * Math.PI) / 180;
  const ct = Math.cos(th);
  const st = Math.sin(th);
  const R = dFrame.R;
  const hR = [
    R[0], -ct * R[1] - st * R[2], st * R[1] - ct * R[2],
    R[3], -ct * R[4] - st * R[5], st * R[4] - ct * R[5],
    R[6], -ct * R[7] - st * R[8], st * R[7] - ct * R[8],
  ];
  return makeFrame(hR, [dFrame.t[0], dFrame.t[1], dFrame.t[2]]);
}

function extractColorOriginInDepth(colorToDepth, ext) {
  if (colorToDepth) {
    if ((Array.isArray(colorToDepth) || ArrayBuffer.isView(colorToDepth)) && colorToDepth.length === 16) {
      const t = [colorToDepth[12], colorToDepth[13], colorToDepth[14]];
      if (v3IsFinite(t)) return t;
    } else if ((Array.isArray(colorToDepth) || ArrayBuffer.isView(colorToDepth)) && colorToDepth.length === 3) {
      if (v3IsFinite(colorToDepth)) return [colorToDepth[0], colorToDepth[1], colorToDepth[2]];
    } else if (colorToDepth.t && colorToDepth.t.length >= 3 && v3IsFinite(colorToDepth.t)) {
      return [colorToDepth.t[0], colorToDepth.t[1], colorToDepth.t[2]];
    }
  }
  const cInD = ext && ext.color_origin_in_depth_m;
  if (cInD && cInD.length >= 3 && v3IsFinite(cInD)) {
    return [cInD[0], cInD[1], cInD[2]];
  }
  return null;
}

function shouldBuildTripod(showTripod, calibrated, poseValid, posY, upDot, floorY) {
  if (!poseValid || !Number.isFinite(posY) || !Number.isFinite(upDot) || !Number.isFinite(floorY)) {
    return false;
  }
  if (showTripod === false || showTripod === 'never' || showTripod === 'none') return false;
  if (showTripod === true || showTripod === 'always') {
    return posY >= floorY + 0.25 && upDot > 0.05;
  }
  // 'auto': calibrated, standing height, and upright (not inverted or ceiling-mounted).
  // 1e-5 m tolerance absorbs Float32Array rounding on exact 0.35 / 2.4 m mat4 inputs.
  return (
    Boolean(calibrated) &&
    posY >= floorY + TRIPOD_MIN_HEIGHT_M - 1e-5 &&
    posY <= floorY + TRIPOD_MAX_HEIGHT_M + 1e-5 &&
    upDot > TRIPOD_MIN_UP_DOT
  );
}

// Build a right-handed orthonormal basis (u, v, w) with w = norm(axis), u x v = w.
function makeBasis(axis, hint = null) {
  const w = v3Norm(axis, [0, 1, 0]);
  let ref = hint && v3Len(hint) > EPS ? hint : null;
  if (!ref || Math.abs(v3Dot(w, v3Norm(ref, [0, 1, 0]))) > 0.92) {
    ref = Math.abs(w[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  }
  const u = v3Norm(v3Cross(ref, w), [1, 0, 0]);
  const v = v3Cross(w, u);
  return { u, v, w };
}

class MeshBuilder {
  constructor() {
    this.verts = [];
    this.indices = [];
    this.frame = null;
  }

  setFrame(frame) {
    this.frame = frame;
  }

  pushVert(p, n, mat) {
    const wp = this.frame ? applyFramePoint(this.frame, p) : p;
    const wnRaw = this.frame ? applyFrameDir(this.frame, n) : n;
    const nLen = Math.hypot(wnRaw[0], wnRaw[1], wnRaw[2]);
    const nx = nLen > EPS ? wnRaw[0] / nLen : 0;
    const ny = nLen > EPS ? wnRaw[1] / nLen : 1;
    const nz = nLen > EPS ? wnRaw[2] / nLen : 0;
    const c = mat.color;
    const idx = this.verts.length / STRIDE_FLOATS;
    this.verts.push(
      wp[0],
      wp[1],
      wp[2],
      nx,
      ny,
      nz,
      clamp(c[0], 0, 1),
      clamp(c[1], 0, 1),
      clamp(c[2], 0, 1),
      clamp(mat.metallic, 0, 1),
      clamp(mat.roughness, 0.04, 1),
      clamp(mat.emissive, 0, 2),
    );
    return idx;
  }

  tri(a, b, c) {
    this.indices.push(a, b, c);
  }

  // CCW quad (a, b, c, d): (b - a) x (c - a) points along outward normal.
  quad(a, b, c, d) {
    this.indices.push(a, b, c, a, c, d);
  }

  toMeshData() {
    return {
      vertices: new Float32Array(this.verts),
      indices: new Uint32Array(this.indices),
      strideFloats: STRIDE_FLOATS,
    };
  }
}

// --- Core procedural geometry primitives (all strictly CCW outward) ---

function addBox(mb, center, size, mat, basis = null) {
  const u = basis ? basis.u : [1, 0, 0];
  const v = basis ? basis.v : [0, 1, 0];
  const w = basis ? basis.w : [0, 0, 1];
  const hx = size[0] * 0.5;
  const hy = size[1] * 0.5;
  const hz = size[2] * 0.5;

  // Each entry: [normal, s, t, hn, hs, ht] with s x t = normal.
  const faces = [
    [u, v, w, hx, hy, hz],
    [v3Scale(u, -1), w, v, hx, hz, hy],
    [v, w, u, hy, hz, hx],
    [v3Scale(v, -1), u, w, hy, hx, hz],
    [w, u, v, hz, hx, hy],
    [v3Scale(w, -1), v, u, hz, hy, hx],
  ];

  for (let f = 0; f < 6; f++) {
    const [n, s, t, hn, hs, ht] = faces[f];
    const fc = v3Add(center, v3Scale(n, hn));
    const sv = v3Scale(s, hs);
    const tv = v3Scale(t, ht);
    const i0 = mb.pushVert(v3Sub(v3Sub(fc, sv), tv), n, mat);
    const i1 = mb.pushVert(v3Sub(v3Add(fc, sv), tv), n, mat);
    const i2 = mb.pushVert(v3Add(v3Add(fc, sv), tv), n, mat);
    const i3 = mb.pushVert(v3Add(v3Sub(fc, sv), tv), n, mat);
    mb.quad(i0, i1, i2, i3);
  }
}

// CCW rounded-rectangle 2D loop in (u, v) centered at (0, 0).
// Each corner arc includes both axis-aligned endpoints so flat edges have zero normal bleed.
function sampleRoundedRect(w, h, r, cornerSegs) {
  const hw = Math.max(1e-5, w * 0.5);
  const hh = Math.max(1e-5, h * 0.5);
  const cr = clamp(r, 1e-5, Math.min(hw, hh) - 1e-5);
  const ix = hw - cr;
  const iy = hh - cr;
  const corners = [
    [ix, iy, 0],
    [-ix, iy, Math.PI * 0.5],
    [-ix, -iy, Math.PI],
    [ix, -iy, Math.PI * 1.5],
  ];
  const pts = [];
  for (let c = 0; c < 4; c++) {
    const [cx, cy, a0] = corners[c];
    for (let s = 0; s <= cornerSegs; s++) {
      const a = a0 + (s / cornerSegs) * (Math.PI * 0.5);
      const ca = Math.cos(a);
      const sa = Math.sin(a);
      pts.push({ x: cx + cr * ca, y: cy + cr * sa, nx: ca, ny: sa });
    }
  }
  return pts;
}

// Loft a rounded-rectangle along basis.w (u x v = w).
// stations: array of { z, inset, mat?, smooth? } ordered so exterior faces T_i x T_s,
// i.e. (dz * radial - dr * w) where dr = inset0 - inset1, dz = z1 - z0.
// Each segment k (from stations[k] to stations[k+1]) uses stations[k].mat (or defaultMat).
// If stations[k].smooth is true and adjacent segments also have smooth true, normals blend.
function addRoundedRectLoft(mb, origin, basis, wSize, hSize, rOuter, cornerSegs, stations, defaultMat) {
  const { u, v, w } = basis;
  const nSeg = stations.length - 1;
  if (nSeg < 1) return;

  const segN = [];
  const rings = stations.map((st) => {
    const ins = st.inset;
    return sampleRoundedRect(
      wSize - 2 * ins,
      hSize - 2 * ins,
      Math.max(0.0003, rOuter - ins),
      cornerSegs,
    );
  });

  for (let k = 0; k < nSeg; k++) {
    const s0 = stations[k];
    const s1 = stations[k + 1];
    const dr = s0.inset - s1.inset;
    const dz = s1.z - s0.z;
    const len = Math.hypot(dr, dz);
    if (len <= EPS) {
      segN.push(null);
    } else {
      segN.push([dz / len, -dr / len]); // [nr, nz]
    }
  }

  const nPts = rings[0].length;
  for (let k = 0; k < nSeg; k++) {
    const sn = segN[k];
    if (!sn) continue;
    const s0 = stations[k];
    const s1 = stations[k + 1];
    const mat = s0.mat || defaultMat;

    let n0r = sn[0], n0z = sn[1];
    let n1r = sn[0], n1z = sn[1];
    if (s0.smooth && k > 0 && segN[k - 1] && stations[k - 1].smooth) {
      const pr = segN[k - 1][0] + sn[0];
      const pz = segN[k - 1][1] + sn[1];
      const pl = Math.hypot(pr, pz);
      if (pl > EPS) {
        n0r = pr / pl;
        n0z = pz / pl;
      }
    }
    if (s0.smooth && k + 1 < nSeg && segN[k + 1] && s1.smooth) {
      const nr = sn[0] + segN[k + 1][0];
      const nz = sn[1] + segN[k + 1][1];
      const nl = Math.hypot(nr, nz);
      if (nl > EPS) {
        n1r = nr / nl;
        n1z = nz / nl;
      }
    }

    const r0 = rings[k];
    const r1 = rings[k + 1];
    const idx0 = new Array(nPts);
    const idx1 = new Array(nPts);

    for (let i = 0; i < nPts; i++) {
      const p0 = r0[i];
      const p1 = r1[i];
      const pos0 = [
        origin[0] + u[0] * p0.x + v[0] * p0.y + w[0] * s0.z,
        origin[1] + u[1] * p0.x + v[1] * p0.y + w[1] * s0.z,
        origin[2] + u[2] * p0.x + v[2] * p0.y + w[2] * s0.z,
      ];
      const nrm0 = [
        (u[0] * p0.nx + v[0] * p0.ny) * n0r + w[0] * n0z,
        (u[1] * p0.nx + v[1] * p0.ny) * n0r + w[1] * n0z,
        (u[2] * p0.nx + v[2] * p0.ny) * n0r + w[2] * n0z,
      ];
      const pos1 = [
        origin[0] + u[0] * p1.x + v[0] * p1.y + w[0] * s1.z,
        origin[1] + u[1] * p1.x + v[1] * p1.y + w[1] * s1.z,
        origin[2] + u[2] * p1.x + v[2] * p1.y + w[2] * s1.z,
      ];
      const nrm1 = [
        (u[0] * p1.nx + v[0] * p1.ny) * n1r + w[0] * n1z,
        (u[1] * p1.nx + v[1] * p1.ny) * n1r + w[1] * n1z,
        (u[2] * p1.nx + v[2] * p1.ny) * n1r + w[2] * n1z,
      ];
      idx0[i] = mb.pushVert(pos0, nrm0, mat);
      idx1[i] = mb.pushVert(pos1, nrm1, mat);
    }

    for (let i = 0; i < nPts; i++) {
      const j = (i + 1) % nPts;
      mb.quad(idx0[i], idx0[j], idx1[j], idx1[i]);
    }
  }
}

function addRoundedRectCap(mb, origin, basis, z, wSize, hSize, r, cornerSegs, faceSign, mat) {
  const { u, v, w } = basis;
  const pts = sampleRoundedRect(wSize, hSize, r, cornerSegs);
  const nrm = v3Scale(w, faceSign);
  const cPos = v3Add(origin, v3Scale(w, z));
  const cIdx = mb.pushVert(cPos, nrm, mat);
  const ring = pts.map((p) =>
    mb.pushVert(
      [
        cPos[0] + u[0] * p.x + v[0] * p.y,
        cPos[1] + u[1] * p.x + v[1] * p.y,
        cPos[2] + u[2] * p.x + v[2] * p.y,
      ],
      nrm,
      mat,
    ),
  );
  for (let i = 0; i < ring.length; i++) {
    const j = (i + 1) % ring.length;
    if (faceSign > 0) {
      mb.tri(cIdx, ring[i], ring[j]);
    } else {
      mb.tri(cIdx, ring[j], ring[i]);
    }
  }
}

// Closed beveled rounded-rectangle prism from z0 to z1 along basis.w.
function addRoundedRectPrism(mb, origin, basis, z0, z1, wSize, hSize, r, bevel, cornerSegs, mat) {
  const b = Math.min(bevel, (z1 - z0) * 0.35, Math.min(wSize, hSize) * 0.25);
  const stations =
    b > 1e-5
      ? [
          { z: z0, inset: b },
          { z: z0 + b, inset: 0 },
          { z: z1 - b, inset: 0 },
          { z: z1, inset: b },
        ]
      : [
          { z: z0, inset: 0 },
          { z: z1, inset: 0 },
        ];
  addRoundedRectLoft(mb, origin, basis, wSize, hSize, r, cornerSegs, stations, mat);
  const capR = Math.max(0.0003, r - b);
  addRoundedRectCap(mb, origin, basis, z0, wSize - 2 * b, hSize - 2 * b, capR, cornerSegs, -1, mat);
  addRoundedRectCap(mb, origin, basis, z1, wSize - 2 * b, hSize - 2 * b, capR, cornerSegs, 1, mat);
}

// Surface of revolution around `axis` passing through `origin`.
// profile: array of { r, z, mat?, smooth?, nr?, nz? } ordered so exterior faces
// (dz * radial - dr * w) where dr = r1 - r0, dz = z1 - z0.
function addLathe(mb, origin, axis, profile, segs, defaultMat, hint = null) {
  const { u, v, w } = makeBasis(axis, hint);
  const nSeg = profile.length - 1;
  if (nSeg < 1) return;

  const cos = new Float64Array(segs);
  const sin = new Float64Array(segs);
  for (let i = 0; i < segs; i++) {
    const a = (i / segs) * TWO_PI;
    cos[i] = Math.cos(a);
    sin[i] = Math.sin(a);
  }

  const segN = [];
  for (let k = 0; k < nSeg; k++) {
    const dr = profile[k + 1].r - profile[k].r;
    const dz = profile[k + 1].z - profile[k].z;
    const len = Math.hypot(dr, dz);
    segN.push(len > EPS ? [dz / len, -dr / len] : null);
  }

  for (let k = 0; k < nSeg; k++) {
    const sn = segN[k];
    if (!sn) continue;
    const p0 = profile[k];
    const p1 = profile[k + 1];
    if (p0.r <= 1e-7 && p1.r <= 1e-7) continue;
    const mat = p0.mat || defaultMat;

    let n0r = p0.nr !== undefined ? p0.nr : sn[0];
    let n0z = p0.nz !== undefined ? p0.nz : sn[1];
    let n1r = p1.nr !== undefined ? p1.nr : sn[0];
    let n1z = p1.nz !== undefined ? p1.nz : sn[1];

    if (p0.nr === undefined && p0.smooth && k > 0 && segN[k - 1] && profile[k - 1].smooth) {
      const ar = segN[k - 1][0] + sn[0];
      const az = segN[k - 1][1] + sn[1];
      const al = Math.hypot(ar, az);
      if (al > EPS) {
        n0r = ar / al;
        n0z = az / al;
      }
    }
    if (p1.nr === undefined && p0.smooth && k + 1 < nSeg && segN[k + 1] && p1.smooth) {
      const ar = sn[0] + segN[k + 1][0];
      const az = sn[1] + segN[k + 1][1];
      const al = Math.hypot(ar, az);
      if (al > EPS) {
        n1r = ar / al;
        n1z = az / al;
      }
    }

    const c0 = v3Add(origin, v3Scale(w, p0.z));
    const c1 = v3Add(origin, v3Scale(w, p1.z));

    if (p0.r <= 1e-7) {
      const poleN = v3Scale(w, n0z >= 0 ? 1 : -1);
      const poleIdx = mb.pushVert(c0, poleN, mat);
      const ring1 = new Array(segs);
      for (let i = 0; i < segs; i++) {
        const rx = u[0] * cos[i] + v[0] * sin[i];
        const ry = u[1] * cos[i] + v[1] * sin[i];
        const rz = u[2] * cos[i] + v[2] * sin[i];
        ring1[i] = mb.pushVert(
          [c1[0] + rx * p1.r, c1[1] + ry * p1.r, c1[2] + rz * p1.r],
          [rx * n1r + w[0] * n1z, ry * n1r + w[1] * n1z, rz * n1r + w[2] * n1z],
          mat,
        );
      }
      for (let i = 0; i < segs; i++) {
        const j = (i + 1) % segs;
        // (ring1[j] - pole) x (ring1[i] - pole) = -w when dr > 0, matching T_i x T_s.
        mb.tri(poleIdx, ring1[j], ring1[i]);
      }
    } else if (p1.r <= 1e-7) {
      const poleN = v3Scale(w, n1z >= 0 ? 1 : -1);
      const poleIdx = mb.pushVert(c1, poleN, mat);
      const ring0 = new Array(segs);
      for (let i = 0; i < segs; i++) {
        const rx = u[0] * cos[i] + v[0] * sin[i];
        const ry = u[1] * cos[i] + v[1] * sin[i];
        const rz = u[2] * cos[i] + v[2] * sin[i];
        ring0[i] = mb.pushVert(
          [c0[0] + rx * p0.r, c0[1] + ry * p0.r, c0[2] + rz * p0.r],
          [rx * n0r + w[0] * n0z, ry * n0r + w[1] * n0z, rz * n0r + w[2] * n0z],
          mat,
        );
      }
      for (let i = 0; i < segs; i++) {
        const j = (i + 1) % segs;
        mb.tri(ring0[i], ring0[j], poleIdx);
      }
    } else {
      const ring0 = new Array(segs);
      const ring1 = new Array(segs);
      for (let i = 0; i < segs; i++) {
        const rx = u[0] * cos[i] + v[0] * sin[i];
        const ry = u[1] * cos[i] + v[1] * sin[i];
        const rz = u[2] * cos[i] + v[2] * sin[i];
        ring0[i] = mb.pushVert(
          [c0[0] + rx * p0.r, c0[1] + ry * p0.r, c0[2] + rz * p0.r],
          [rx * n0r + w[0] * n0z, ry * n0r + w[1] * n0z, rz * n0r + w[2] * n0z],
          mat,
        );
        ring1[i] = mb.pushVert(
          [c1[0] + rx * p1.r, c1[1] + ry * p1.r, c1[2] + rz * p1.r],
          [rx * n1r + w[0] * n1z, ry * n1r + w[1] * n1z, rz * n1r + w[2] * n1z],
          mat,
        );
      }
      for (let i = 0; i < segs; i++) {
        const j = (i + 1) % segs;
        mb.quad(ring0[i], ring0[j], ring1[j], ring1[i]);
      }
    }
  }
}

function addCylinderBetween(mb, p0, p1, r0, r1, segs, mat, cap0 = true, cap1 = true) {
  const d = v3Sub(p1, p0);
  const len = v3Len(d);
  if (len <= 1e-6) return;
  const prof = [];
  if (cap0) prof.push({ r: 0, z: 0 });
  prof.push({ r: r0, z: 0 });
  prof.push({ r: r1, z: len });
  if (cap1) prof.push({ r: 0, z: len });
  addLathe(mb, p0, d, prof, segs, mat);
}

function addDisc(mb, center, normal, r, segs, mat) {
  // With axis = normal, going r -> 0 gives dr < 0 => outward normal = +normal.
  addLathe(mb, center, normal, [{ r, z: 0 }, { r: 0, z: 0 }], segs, mat);
}

function addAnnulus(mb, center, normal, rIn, rOut, segs, mat) {
  addLathe(mb, center, normal, [{ r: rOut, z: 0 }, { r: rIn, z: 0 }], segs, mat);
}

function addSphere(mb, center, r, lonSegs, latSegs, mat) {
  const prof = [];
  for (let i = 0; i <= latSegs; i++) {
    const phi = (i / latSegs) * Math.PI; // 0 = south pole (-Y), PI = north pole (+Y)
    const sp = Math.sin(phi);
    const cp = -Math.cos(phi);
    prof.push({
      r: i === 0 || i === latSegs ? 0 : r * sp,
      z: r * cp,
      nr: sp,
      nz: cp,
    });
  }
  addLathe(mb, center, [0, 1, 0], prof, lonSegs, mat);
}

// Convex spherical lens dome facing -Z (in current local frame), centered at `apex`
// with rim radius `rRim` and sag `sag` (dome extends from apex along +axis to +sag).
function addLensDome(mb, apex, backAxis, rRim, sag, lonSegs, rings, mat) {
  const R = (rRim * rRim + sag * sag) / (2 * sag);
  const maxTheta = Math.asin(clamp(rRim / R, 0, 0.99));
  const prof = [];
  for (let i = 0; i <= rings; i++) {
    const th = (i / rings) * maxTheta;
    const st = Math.sin(th);
    const ct = Math.cos(th);
    prof.push({
      r: i === 0 ? 0 : R * st,
      z: R * (1 - ct),
      nr: st,
      nz: -ct, // facing opposite backAxis (i.e. outward toward -Z)
    });
  }
  addLathe(mb, apex, backAxis, prof, lonSegs, mat);
}

// Flat rectangle [x0, x1] x [y0, y1] at local z with an exact circular cutout,
// facing -Z (n = (0, 0, -1)). Includes all 4 exact rectangle corners.
function addFrontRectWithHole(mb, z, x0, x1, y0, y1, cx, cy, r, perSide, mat) {
  const nrm = [0, 0, -1];
  const corners = [
    [x1, y1],
    [x0, y1],
    [x0, y0],
    [x1, y0],
  ];
  const cornerAngles = corners.map(([px, py]) => {
    let a = Math.atan2(py - cy, px - cx);
    if (a < 0) a += TWO_PI;
    return a;
  });

  const angles = [];
  for (let c = 0; c < 4; c++) {
    const a0 = cornerAngles[c];
    let a1 = cornerAngles[(c + 1) % 4];
    if (a1 <= a0) a1 += TWO_PI;
    for (let s = 0; s < perSide; s++) {
      angles.push(a0 + (s / perSide) * (a1 - a0));
    }
  }

  const n = angles.length;
  const inIdx = new Array(n);
  const outIdx = new Array(n);
  for (let i = 0; i < n; i++) {
    const ca = Math.cos(angles[i]);
    const sa = Math.sin(angles[i]);
    const tx = ca > 1e-9 ? (x1 - cx) / ca : ca < -1e-9 ? (x0 - cx) / ca : Infinity;
    const ty = sa > 1e-9 ? (y1 - cy) / sa : sa < -1e-9 ? (y0 - cy) / sa : Infinity;
    const t = Math.min(tx, ty);
    inIdx[i] = mb.pushVert([cx + r * ca, cy + r * sa, z], nrm, mat);
    outIdx[i] = mb.pushVert([cx + t * ca, cy + t * sa, z], nrm, mat);
  }
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    // (in[j] - in[i]) x (out[j] - in[i]) = T_a x radial = -Z.
    mb.quad(inIdx[i], inIdx[j], outIdx[j], outIdx[i]);
  }
}

// Flat rounded-end panel of the front visor facing -Z.
// side = -1 for left end (xOuter < xInner), +1 for right end (xOuter > xInner).
function addFrontVisorEndCap(mb, z, xInner, xOuter, yHalf, rCorner, cornerSegs, side, mat) {
  const nrm = [0, 0, -1];
  const poly = []; // CCW in (x, y)
  const iy = yHalf - rCorner;
  if (side < 0) {
    const ix = xOuter + rCorner;
    poly.push([xInner, yHalf]);
    for (let s = 0; s <= cornerSegs; s++) {
      const a = Math.PI * 0.5 + (s / cornerSegs) * (Math.PI * 0.5);
      poly.push([ix + rCorner * Math.cos(a), iy + rCorner * Math.sin(a)]);
    }
    for (let s = 0; s <= cornerSegs; s++) {
      const a = Math.PI + (s / cornerSegs) * (Math.PI * 0.5);
      poly.push([ix + rCorner * Math.cos(a), -iy + rCorner * Math.sin(a)]);
    }
    poly.push([xInner, -yHalf]);
  } else {
    const ix = xOuter - rCorner;
    poly.push([xInner, -yHalf]);
    for (let s = 0; s <= cornerSegs; s++) {
      const a = Math.PI * 1.5 + (s / cornerSegs) * (Math.PI * 0.5);
      poly.push([ix + rCorner * Math.cos(a), -iy + rCorner * Math.sin(a)]);
    }
    for (let s = 0; s <= cornerSegs; s++) {
      const a = (s / cornerSegs) * (Math.PI * 0.5);
      poly.push([ix + rCorner * Math.cos(a), iy + rCorner * Math.sin(a)]);
    }
    poly.push([xInner, yHalf]);
  }

  const cIdx = mb.pushVert([(xInner + xOuter) * 0.5, 0, z], nrm, mat);
  const ring = poly.map(([px, py]) => mb.pushVert([px, py, z], nrm, mat));
  for (let i = 0; i < ring.length; i++) {
    const j = (i + 1) % ring.length;
    mb.tri(cIdx, ring[j], ring[i]); // CCW when viewed from -Z
  }
}

// Centripetal Catmull-Rom spline (alpha = 0.5) to prevent cusps and overshoots
// across widely varying control-point spacing (e.g. 2 cm near plugs vs 30 cm on floor).
function sampleCentripetalCatmullRom(ctrl, segStepsFn) {
  const n = ctrl.length;
  if (n < 2) return ctrl.slice();
  const pts = [];
  const pStart = v3Add(ctrl[0], v3Sub(ctrl[0], ctrl[1]));
  const pEnd = v3Add(ctrl[n - 1], v3Sub(ctrl[n - 1], ctrl[n - 2]));

  const knot = (t, a, b) => {
    const d = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    return t + Math.max(1e-4, Math.sqrt(d));
  };

  for (let i = 0; i < n - 1; i++) {
    const p0 = i === 0 ? pStart : ctrl[i - 1];
    const p1 = ctrl[i];
    const p2 = ctrl[i + 1];
    const p3 = i + 2 < n ? ctrl[i + 2] : pEnd;

    const t0 = 0;
    const t1 = knot(t0, p0, p1);
    const t2 = knot(t1, p1, p2);
    const t3 = knot(t2, p2, p3);

    const steps = Math.max(1, segStepsFn(p1, p2, i));
    const endS = i === n - 2 ? steps : steps - 1;
    for (let s = 0; s <= endS; s++) {
      const t = t1 + (s / steps) * (t2 - t1);
      const a1 = v3Lerp(p0, p1, (t - t0) / (t1 - t0));
      const a2 = v3Lerp(p1, p2, (t - t1) / (t2 - t1));
      const a3 = v3Lerp(p2, p3, (t - t2) / (t3 - t2));
      const b1 = v3Lerp(a1, a2, (t - t0) / (t2 - t0));
      const b2 = v3Lerp(a2, a3, (t - t1) / (t3 - t1));
      pts.push(v3Lerp(b1, b2, (t - t1) / (t2 - t1)));
    }
  }
  return pts;
}

// Smooth tubular sweep using a parallel-transport (Bishop) frame.
function addTube(mb, rawPoints, radius, radialSegs, mat, opts = {}) {
  const { capStart = true, capEnd = true, minY = null } = opts;
  const pts = [];
  for (let i = 0; i < rawPoints.length; i++) {
    const p = rawPoints[i];
    if (pts.length === 0 || v3Len(v3Sub(p, pts[pts.length - 1])) > 1e-5) {
      pts.push(p);
    }
  }
  const n = pts.length;
  if (n < 2) return;

  const tangents = new Array(n);
  for (let i = 0; i < n; i++) {
    const prev = pts[Math.max(0, i - 1)];
    const next = pts[Math.min(n - 1, i + 1)];
    let diff = v3Sub(next, prev);
    if (v3Len(diff) <= EPS) {
      diff = i + 1 < n ? v3Sub(pts[i + 1], pts[i]) : v3Sub(pts[i], pts[i - 1]);
    }
    tangents[i] = v3Norm(diff, [0, 1, 0]);
  }

  // Initial normal perpendicular to tangents[0].
  let curN = makeBasis(tangents[0]).u;
  const cos = new Float64Array(radialSegs);
  const sin = new Float64Array(radialSegs);
  for (let j = 0; j < radialSegs; j++) {
    const a = (j / radialSegs) * TWO_PI;
    cos[j] = Math.cos(a);
    sin[j] = Math.sin(a);
  }

  const rings = new Array(n);
  const ringPos = new Array(n);
  for (let i = 0; i < n; i++) {
    const T = tangents[i];
    if (i > 0) {
      const prevT = tangents[i - 1];
      const rotAxis = v3Cross(prevT, T);
      const s = v3Len(rotAxis);
      if (s > 1e-7) {
        const k = v3Scale(rotAxis, 1 / s);
        const c = clamp(v3Dot(prevT, T), -1, 1);
        const kDotN = v3Dot(k, curN);
        const kCrossN = v3Cross(k, curN);
        curN = [
          curN[0] * c + kCrossN[0] * s + k[0] * kDotN * (1 - c),
          curN[1] * c + kCrossN[1] * s + k[1] * kDotN * (1 - c),
          curN[2] * c + kCrossN[2] * s + k[2] * kDotN * (1 - c),
        ];
      }
      const proj = v3Sub(curN, v3Scale(T, v3Dot(curN, T)));
      curN = v3Len(proj) > 1e-6 ? v3Norm(proj) : makeBasis(T).u;
    }
    const B = v3Cross(T, curN); // (curN, B, T) is right-handed: curN x B = T.
    const center = pts[i];
    const ring = new Array(radialSegs);
    const rPos = i === 0 || i === n - 1 ? new Array(radialSegs) : null;
    for (let j = 0; j < radialSegs; j++) {
      const rx = curN[0] * cos[j] + B[0] * sin[j];
      const ry = curN[1] * cos[j] + B[1] * sin[j];
      const rz = curN[2] * cos[j] + B[2] * sin[j];
      let py = center[1] + ry * radius;
      if (minY !== null && py < minY) py = minY;
      const p = [center[0] + rx * radius, py, center[2] + rz * radius];
      if (rPos) rPos[j] = p;
      ring[j] = mb.pushVert(p, [rx, ry, rz], mat);
    }
    rings[i] = ring;
    ringPos[i] = rPos;
  }

  for (let i = 0; i < n - 1; i++) {
    const r0 = rings[i];
    const r1 = rings[i + 1];
    for (let j = 0; j < radialSegs; j++) {
      const jn = (j + 1) % radialSegs;
      mb.quad(r0[j], r0[jn], r1[jn], r1[j]);
    }
  }

  if (capStart) {
    const n0 = v3Scale(tangents[0], -1);
    const c0 = [pts[0][0], minY !== null ? Math.max(minY, pts[0][1]) : pts[0][1], pts[0][2]];
    const ci = mb.pushVert(c0, n0, mat);
    const capRing = ringPos[0].map((p) => mb.pushVert(p, n0, mat));
    for (let j = 0; j < radialSegs; j++) {
      mb.tri(ci, capRing[(j + 1) % radialSegs], capRing[j]);
    }
  }
  if (capEnd) {
    const n1 = tangents[n - 1];
    const last = pts[n - 1];
    const c1 = [last[0], minY !== null ? Math.max(minY, last[1]) : last[1], last[2]];
    const ci = mb.pushVert(c1, n1, mat);
    const capRing = ringPos[n - 1].map((p) => mb.pushVert(p, n1, mat));
    for (let j = 0; j < radialSegs; j++) {
      mb.tri(ci, capRing[j], capRing[(j + 1) % radialSegs]);
    }
  }
}

// --- Azure Kinect DK 1:1 housing & emissive optics ---

function addSyncPlug(mb, jx, ioY = REAR_IO_Y, rearPlateZ = REAR_PLATE_Z) {
  // 3.5 mm TRS plug: gold/brass shoulder, dark anodized barrel, ribbed strain-relief boot
  // tapering cleanly to the r = 0.0045 m sync cable.
  addLathe(
    mb,
    [jx, ioY, rearPlateZ + 0.0024],
    [0, 0, 1],
    [
      { r: 0.0032, z: 0.0, mat: MAT.brassTip },
      { r: 0.0032, z: 0.0022, mat: MAT.brassTip },
      { r: 0.0054, z: 0.0028, mat: MAT.plugBody },
      { r: 0.0054, z: 0.0155, mat: MAT.plugBody },
      { r: 0.0050, z: 0.0168, mat: MAT.plugBoot },
      { r: 0.0044, z: 0.0180, mat: MAT.plugBoot },
      { r: 0.0049, z: 0.0192, mat: MAT.plugBoot },
      { r: 0.0045, z: 0.0245, mat: MAT.plugBoot },
      { r: 0.0, z: 0.0245, mat: MAT.plugBoot },
    ],
    14,
    MAT.plugBody,
  );
}

function buildKinectHousing(cam, hFrame, dFrame, hasSyncIn, hasSyncOut, fallbackIndex = 0) {
  const housing = new MeshBuilder();
  const emissive = new MeshBuilder();
  housing.setFrame(hFrame);
  emissive.setFrame(hFrame);

  const sensorRgb = (cam && Array.isArray(cam.color_rgb) && cam.color_rgb.length === 3 && v3IsFinite(cam.color_rgb))
    ? cam.color_rgb
    : getSensorStyle(fallbackIndex, null).srgb;
  const matAccentRing = {
    color: sensorRgb,
    metallic: 0.15,
    roughness: 0.25,
    emissive: 1.15,
  };
  const matTofGlowRing = {
    color: sensorRgb,
    metallic: 0.1,
    roughness: 0.18,
    emissive: 1.35,
  };
  const matTofGlint = {
    color: v3Lerp(sensorRgb, [1, 1, 1], 0.48),
    metallic: 0.05,
    roughness: 0.1,
    emissive: 1.65,
  };
  const matStatusLed = {
    color: [0.94, 0.97, 1.0],
    metallic: 0.0,
    roughness: 0.15,
    emissive: 1.65,
  };
  const matRearLed = {
    color: [0.92, 0.96, 1.0],
    metallic: 0.0,
    roughness: 0.2,
    emissive: 0.85,
  };
  const matVcselGlow = {
    color: [0.48, 0.055, 0.08],
    metallic: 0.0,
    roughness: 0.25,
    emissive: 0.16,
  };

  const zBasis = { u: [1, 0, 0], v: [0, 1, 0], w: [0, 0, 1] };
  const yBasis = { u: [1, 0, 0], v: [0, 0, -1], w: [0, 1, 0] }; // u x v = +Y
  const shellOrigin = [DK_CX, 0, 0];
  const cornerSegs = 6;
  const visorZ = 0.0008; // Strictly behind D0 optical center z = 0 so beams/glint never clip.
  const visorInset = 0.0022;
  const rearPlateZ = 0.1202;
  const rearInset = 0.0026;

  // 1. Matte-white anodized aluminum outer sleeve with beveled front/rear rims,
  //    subtle front seam groove, and recessed rear accent-collar channel.
  const shellStations = [
    // Front inner recess wall (dark gasket) -> chamfered white front lip
    { z: visorZ, inset: visorInset, mat: MAT.visorGasket },
    { z: -0.0011, inset: visorInset, mat: MAT.whiteBevel },
    { z: DK_Z_FRONT, inset: 0.0014, mat: MAT.whiteBevel },
    { z: DK_Z_FRONT, inset: 0.0009, mat: MAT.whiteBevel, smooth: true },
    { z: -0.0015, inset: 0.0003, mat: MAT.whiteBevel, smooth: true },
    { z: -0.0005, inset: 0.0, mat: MAT.whiteShell },
    // Subtle dark circumferential parting groove just behind front bezel
    { z: 0.0032, inset: 0.0, mat: MAT.seamDark },
    { z: 0.0034, inset: 0.00045, mat: MAT.seamDark },
    { z: 0.0042, inset: 0.00045, mat: MAT.seamDark },
    { z: 0.0044, inset: 0.0, mat: MAT.whiteShell },
    // Main continuous matte-white anodized body
    { z: 0.1132, inset: 0.0, mat: MAT.seamDark },
    // Recessed rear channel backing the crisp sensor-colored accent collar
    { z: 0.1136, inset: 0.00065, mat: MAT.seamDark },
    { z: 0.1186, inset: 0.00065, mat: MAT.seamDark },
    { z: 0.1190, inset: 0.0, mat: MAT.whiteShell },
    // Rear beveled rim returning inward to recessed I/O faceplate
    { z: 0.1225, inset: 0.0, mat: MAT.whiteBevel, smooth: true },
    { z: 0.1235, inset: 0.0003, mat: MAT.whiteBevel, smooth: true },
    { z: DK_Z_BACK, inset: 0.0010, mat: MAT.whiteBevel },
    { z: DK_Z_BACK, inset: 0.0017, mat: MAT.whiteBevel },
    { z: 0.1230, inset: rearInset, mat: MAT.seamDark },
    { z: rearPlateZ, inset: rearInset },
  ];
  addRoundedRectLoft(housing, shellOrigin, zBasis, DK_W, DK_H, DK_CORNER_R, cornerSegs, shellStations, MAT.whiteShell);

  // Crisp sensor-colored accent collar ring seated inside the rear channel (in emissiveLens).
  addRoundedRectLoft(
    emissive,
    shellOrigin,
    zBasis,
    DK_W,
    DK_H,
    DK_CORNER_R,
    cornerSegs,
    [
      { z: 0.1142, inset: 0.0006 },
      { z: 0.1145, inset: 0.00012 },
      { z: 0.1177, inset: 0.00012 },
      { z: 0.1180, inset: 0.0006 },
    ],
    matAccentRing,
  );

  // 2. Glossy obsidian-black front visor with genuine circular cutouts for D0 and PV0.
  const vx0 = DK_CX - DK_W * 0.5 + visorInset; // -0.0373
  const vx1 = DK_CX + DK_W * 0.5 - visorInset; // +0.0613
  const vyHalf = DK_H * 0.5 - visorInset; // 0.0173
  const vCornerR = DK_CORNER_R - visorInset; // 0.0046

  // Transform calibrated PV0 RGB optical origin into housing local frame.
  let rgbX = 0.0319;
  let rgbY = -0.0022;
  const cInD = cam.extrinsics && cam.extrinsics.color_origin_in_depth_m;
  if (cInD && cInD.length === 3 && v3IsFinite(cInD)) {
    const cWorldOffset = applyFrameDir(dFrame, cInD);
    const cInH = applyInverseFrameDir(hFrame, cWorldOffset);
    rgbX = clamp(cInH[0], 0.0285, 0.0355);
    rgbY = clamp(cInH[1], -0.0085, 0.0085);
  }

  const d0HoleR = 0.0086;
  const pv0HoleR = 0.0050;
  addFrontVisorEndCap(housing, visorZ, -0.012, vx0, vyHalf, vCornerR, cornerSegs, -1, MAT.visorGlass);
  addFrontRectWithHole(housing, visorZ, -0.012, 0.012, -vyHalf, vyHalf, 0, 0, d0HoleR, 6, MAT.visorGlass);
  // Center bridge between D0 and PV0 panels (facing -Z).
  {
    const nrm = [0, 0, -1];
    const i0 = housing.pushVert([0.012, -vyHalf, visorZ], nrm, MAT.visorGlass);
    const i1 = housing.pushVert([0.012, vyHalf, visorZ], nrm, MAT.visorGlass);
    const i2 = housing.pushVert([0.022, vyHalf, visorZ], nrm, MAT.visorGlass);
    const i3 = housing.pushVert([0.022, -vyHalf, visorZ], nrm, MAT.visorGlass);
    housing.quad(i0, i1, i2, i3);
  }
  addFrontRectWithHole(housing, visorZ, 0.022, 0.042, -vyHalf, vyHalf, rgbX, rgbY, pv0HoleR, 5, MAT.visorGlass);
  addFrontVisorEndCap(housing, visorZ, 0.042, vx1, vyHalf, vCornerR, cornerSegs, 1, MAT.visorGlass);

  // 3. D0 1MP ToF depth lens barrel at exact (0, 0, 0) (recessed behind z = 0).
  //    Ordered from inner cavity center outward to visor so (dz*radial - dr*Z) faces air.
  addLathe(
    housing,
    [0, 0, 0],
    [0, 0, 1],
    [
      { r: 0.0, z: 0.0048, mat: MAT.portCavity },
      { r: 0.0061, z: 0.0048, mat: MAT.lensBarrel },
      { r: 0.0061, z: 0.0026, mat: MAT.lensRetainer },
      { r: 0.0065, z: 0.0023, mat: MAT.lensRetainer },
      { r: 0.0066, z: 0.0019, mat: MAT.lensBarrel },
      { r: 0.0079, z: 0.0019, mat: MAT.lensBarrel },
      { r: 0.0083, z: 0.00035, mat: MAT.lensBezel },
      { r: 0.0092, z: 0.00030, mat: MAT.lensBezel },
      { r: 0.0098, z: visorZ, mat: MAT.lensBezel },
    ],
    28,
    MAT.lensBezel,
  );
  // Subtle 6 deg downward-tilted coated convex ToF front glass element.
  const tiltRad = ((cam.internal_depth_tilt_deg ?? 6.0) * Math.PI) / 180;
  const tofBackAxis = [0, Math.sin(tiltRad), Math.cos(tiltRad)]; // -axis points 6 deg down from -Z
  addLensDome(housing, [0, 0, 0.0021], tofBackAxis, 0.0059, 0.0017, 24, 5, MAT.tofGlass);

  // Active D0 glowing optical ring + subtle inner aperture glint (in emissiveLens, behind z = 0).
  addAnnulus(emissive, [0, 0, 0.00155], [0, 0, -1], 0.00675, 0.00775, 28, matTofGlowRing);
  addDisc(emissive, [0, 0, 0.00165], [0, 0, -1], 0.00125, 16, matTofGlint);

  // 4. PV0 12MP RGB lens barrel at calibrated (rgbX, rgbY).
  addLathe(
    housing,
    [rgbX, rgbY, 0],
    [0, 0, 1],
    [
      { r: 0.0, z: 0.0038, mat: MAT.portCavity },
      { r: 0.0036, z: 0.0038, mat: MAT.lensBarrel },
      { r: 0.0037, z: 0.0022, mat: MAT.lensRetainer },
      { r: 0.0042, z: 0.0019, mat: MAT.lensBarrel },
      { r: 0.0047, z: 0.00042, mat: MAT.lensBezel },
      { r: 0.0054, z: 0.00038, mat: MAT.lensBezel },
      { r: 0.0060, z: visorZ, mat: MAT.lensBezel },
    ],
    22,
    MAT.lensBezel,
  );
  addLensDome(housing, [rgbX, rgbY, 0.0020], [0, 0, 1], 0.0035, 0.0012, 18, 4, MAT.rgbGlass);
  addAnnulus(housing, [rgbX, rgbY, 0.00185], [0, 0, -1], 0.0015, 0.00195, 16, MAT.lensRetainer);

  // 5. Dark-tinted 850 nm IR VCSEL illuminator window on the -X side of D0.
  const vcselX = -0.0215;
  addRoundedRectLoft(
    housing,
    [vcselX, 0, 0],
    zBasis,
    0.0144,
    0.0102,
    0.0020,
    3,
    [
      { z: 0.00062, inset: 0.0011, mat: MAT.lensBarrel },
      { z: 0.00042, inset: 0.0008, mat: MAT.lensBezel },
      { z: 0.00042, inset: 0.0003, mat: MAT.lensBezel },
      { z: visorZ, inset: 0.0, mat: MAT.lensBezel },
    ],
    MAT.lensBezel,
  );
  addRoundedRectCap(housing, [vcselX, 0, 0], zBasis, 0.00062, 0.0122, 0.0080, 0.0010, 3, -1, MAT.vcselWindow);
  // Very faint 850 nm dual-emitter diode glow (subtle in macro close-up).
  addDisc(emissive, [vcselX - 0.0022, 0, 0.00046], [0, 0, -1], 0.00072, 10, matVcselGlow);
  addDisc(emissive, [vcselX + 0.0022, 0, 0.00046], [0, 0, -1], 0.00072, 10, matVcselGlow);

  // 6. Tiny white streaming-status LED beside PV0.
  const ledX = 0.0495;
  const ledY = -0.0018;
  addLathe(
    housing,
    [ledX, ledY, 0],
    [0, 0, 1],
    [
      { r: 0.0013, z: 0.00052 },
      { r: 0.0018, z: 0.00050 },
      { r: 0.0021, z: visorZ },
    ],
    12,
    MAT.lensBezel,
  );
  addDisc(emissive, [ledX, ledY, 0.00048], [0, 0, -1], 0.00125, 12, matStatusLed);

  // 7. Top-face 7-microphone circular pinhole array (raised +0.22 mm to avoid z-fighting)
  //    plus subtle circular seam and rear ventilation louver slots.
  const topY = DK_H * 0.5; // +0.0195
  const micY = topY + 0.00022;
  const micCx = DK_CX;
  const micCz = 0.052;
  const micRingR = 0.028;
  addAnnulus(housing, [micCx, micY, micCz], [0, 1, 0], 0.0330, 0.0339, 36, MAT.micSeam);

  const micCenters = [[micCx, micCz]];
  for (let i = 0; i < 6; i++) {
    const a = (i / 6) * TWO_PI + Math.PI / 6;
    micCenters.push([micCx + micRingR * Math.cos(a), micCz + micRingR * Math.sin(a)]);
  }
  for (const [mx, mz] of micCenters) {
    // Disjoint annulus + inner disc for zero coplanar overlap.
    addAnnulus(housing, [mx, micY, mz], [0, 1, 0], 0.00155, 0.00235, 12, MAT.micRim);
    addDisc(housing, [mx, micY, mz], [0, 1, 0], 0.00155, 12, MAT.micHole);
  }

  // Rear top ventilation louver slots (9 crisp slim slots).
  const nTopVents = 9;
  const ventSpan = 0.056;
  for (let i = 0; i < nTopVents; i++) {
    const t = i / (nTopVents - 1) - 0.5;
    const vx = DK_CX + t * ventSpan;
    addRoundedRectPrism(
      housing,
      [vx, topY, 0.1005],
      yBasis,
      -0.0001,
      0.00024,
      0.0026,
      0.0105,
      0.0011,
      0.00012,
      2,
      MAT.ventSlot,
    );
  }

  // 8. Rear I/O faceplate (+Z recessed face at z = 0.1202).
  addRoundedRectCap(
    housing,
    shellOrigin,
    zBasis,
    rearPlateZ,
    DK_W - 2 * rearInset,
    DK_H - 2 * rearInset,
    DK_CORNER_R - rearInset,
    cornerSegs,
    1,
    MAT.rearPlate,
  );

  // Upper rear cooling louver slots.
  const nRearVents = 11;
  for (let i = 0; i < nRearVents; i++) {
    const t = i / (nRearVents - 1) - 0.5;
    addBox(housing, [DK_CX + t * 0.068, 0.0102, rearPlateZ + 0.00025], [0.0032, 0.0046, 0.0005], MAT.portCavity);
  }

  const ioY = -0.0032;

  // DC power barrel jack (x = -0.019).
  const dcX = -0.019;
  addLathe(
    housing,
    [dcX, ioY, rearPlateZ],
    [0, 0, 1],
    [
      { r: 0.0040, z: 0.0, mat: MAT.nickel },
      { r: 0.0040, z: 0.0020, mat: MAT.nickel },
      { r: 0.0028, z: 0.0022, mat: MAT.portCavity },
      { r: 0.0026, z: 0.0004, mat: MAT.portCavity },
      { r: 0.0010, z: 0.0004, mat: MAT.nickel },
      { r: 0.0010, z: 0.0019, mat: MAT.nickel },
      { r: 0.0, z: 0.0019, mat: MAT.nickel },
    ],
    14,
    MAT.nickel,
  );

  // USB-C port + plugged-in overmolded USB-C connector + tapered strain-relief boot (x = -0.002).
  const usbX = -0.002;
  addRoundedRectPrism(housing, [usbX, ioY, rearPlateZ], zBasis, 0.0, 0.0024, 0.0098, 0.0044, 0.0019, 0.0003, 3, MAT.nickel);
  addRoundedRectPrism(housing, [usbX, ioY, rearPlateZ], zBasis, 0.0020, 0.0165, 0.0124, 0.0090, 0.0028, 0.0009, 3, MAT.plugBody);
  addLathe(
    housing,
    [usbX, ioY, rearPlateZ + 0.0160],
    [0, 0, 1],
    [
      { r: 0.0042, z: 0.0 },
      { r: 0.0040, z: 0.0030 },
      { r: 0.0035, z: 0.0038 },
      { r: 0.0040, z: 0.0046 },
      { r: 0.0038, z: 0.0095 },
      { r: 0.0, z: 0.0095 },
    ],
    12,
    MAT.plugBoot,
  );
  const usbBootTipLocal = [usbX, ioY, rearPlateZ + 0.0245];

  // Tiny rear power/sync indicator LED.
  addDisc(emissive, [0.010, ioY, rearPlateZ + 0.0003], [0, 0, 1], 0.00105, 10, matRearLed);

  // Dual 3.5 mm SYNC IN (x = +0.021) and SYNC OUT (x = +0.037) metallic jacks.
  // Ordered so SYNC IN faces decreasing azimuth (prev cam) and SYNC OUT faces increasing azimuth (next cam).
  const addSyncJack = (jx, plugged) => {
    addLathe(
      housing,
      [jx, ioY, rearPlateZ],
      [0, 0, 1],
      [
        { r: 0.0046, z: 0.0, mat: MAT.nickel },
        { r: 0.0046, z: 0.0022, mat: MAT.nickel },
        { r: 0.0038, z: 0.0028, mat: MAT.nickel },
        { r: 0.0021, z: 0.0028, mat: MAT.portCavity },
        { r: 0.0020, z: 0.0005, mat: MAT.portCavity },
        { r: 0.0, z: 0.0005, mat: MAT.portCavity },
      ],
      14,
      MAT.nickel,
    );
    if (!plugged) return null;
    addSyncPlug(housing, jx, ioY, rearPlateZ);
    return [jx, ioY, rearPlateZ + 0.0255];
  };

  const syncInTipLocal = addSyncJack(SYNC_IN_X, hasSyncIn);
  const syncOutTipLocal = addSyncJack(SYNC_OUT_X, hasSyncOut);

  // 9. Matte-dark-gray bottom mounting plate + authentic articulated stand/tilt hinge
  //    + 1/4"-20 Arca-style quick-release plate.
  const botY = -DK_H * 0.5; // -0.0195
  const mountZ = 0.060;
  addRoundedRectPrism(housing, [DK_CX, botY, mountZ], yBasis, -0.0018, 0.0002, 0.078, 0.092, 0.005, 0.0005, 3, MAT.bottomPlate);

  // 4 corner M2.5 mounting screw heads on bottom plate.
  for (const sx of [-0.031, 0.031]) {
    for (const sz of [-0.038, 0.038]) {
      addCylinderBetween(
        housing,
        [DK_CX + sx, botY - 0.0023, mountZ + sz],
        [DK_CX + sx, botY - 0.0017, mountZ + sz],
        0.0022,
        0.0024,
        8,
        MAT.gunmetal,
        true,
        false,
      );
    }
  }

  // Upper articulated stand cradle & dual hinge ears.
  addRoundedRectPrism(housing, [DK_CX, botY, mountZ], yBasis, -0.0075, -0.0016, 0.050, 0.044, 0.004, 0.0008, 3, MAT.standGraphite);
  for (const sx of [-0.019, 0.019]) {
    addBox(housing, [DK_CX + sx, botY - 0.0105, mountZ], [0.009, 0.0085, 0.016], MAT.standGraphite);
  }
  // Center hinge barrel along housing X with brushed-gunmetal end caps.
  const hingeY = botY - 0.0125; // -0.0320
  addCylinderBetween(
    housing,
    [DK_CX - 0.0245, hingeY, mountZ],
    [DK_CX + 0.0245, hingeY, mountZ],
    0.0066,
    0.0066,
    16,
    MAT.standGraphite,
  );
  for (const s of [-1, 1]) {
    addCylinderBetween(
      housing,
      [DK_CX + s * 0.0245, hingeY, mountZ],
      [DK_CX + s * 0.0268, hingeY, mountZ],
      0.0052,
      0.0044,
      14,
      MAT.gunmetal,
    );
  }
  // Lower hinge yoke + compact stand base plate.
  addBox(housing, [DK_CX, hingeY - 0.0042, mountZ], [0.026, 0.0075, 0.014], MAT.standGraphite);
  addRoundedRectPrism(housing, [DK_CX, 0, mountZ], yBasis, -0.0425, -0.0365, 0.048, 0.052, 0.004, 0.0009, 3, MAT.standGraphite);
  // 1/4"-20 quick-release plate (dovetail-stepped).
  addRoundedRectPrism(housing, [DK_CX, 0, mountZ], yBasis, -0.0495, -0.0422, 0.040, 0.042, 0.0028, 0.0008, 2, MAT.gunmetal);

  // Compute world-space connection anchors.
  const qrBottomLocal = [DK_CX, -0.0495, mountZ];
  const ballCenterLocal = [DK_CX, -0.0725, mountZ];
  const topCenterWorld = applyFramePoint(hFrame, [DK_CX, topY, (DK_Z_FRONT + DK_Z_BACK) * 0.5]);
  const hBackWorld = v3Norm(applyFrameDir(hFrame, [0, 0, 1]));

  return {
    housing,
    emissive,
    matAccentRing,
    qrBottomLocal,
    ballCenterWorld: applyFramePoint(hFrame, ballCenterLocal),
    labelAnchorWorld: [topCenterWorld[0], topCenterWorld[1] + 0.11, topCenterWorld[2]],
    hBackWorld,
    usbBootTipWorld: applyFramePoint(hFrame, usbBootTipLocal),
    syncInTipWorld: syncInTipLocal ? applyFramePoint(hFrame, syncInTipLocal) : null,
    syncOutTipWorld: syncOutTipLocal ? applyFramePoint(hFrame, syncOutTipLocal) : null,
    syncInSocketTipWorld: applyFramePoint(hFrame, [SYNC_IN_X, ioY, rearPlateZ + 0.0255]),
    syncOutSocketTipWorld: applyFramePoint(hFrame, [SYNC_OUT_X, ioY, rearPlateZ + 0.0255]),
    syncInPlugged: Boolean(hasSyncIn),
    syncOutPlugged: Boolean(hasSyncOut),
  };
}

// --- Studio tripod (grounded strictly flush on y = floorY) ---

function buildStudioTripod(hFrame, qrBottomLocal, ballCenterWorld, emissiveMb, matAccentRing, floorY = 0) {
  const relBy = ballCenterWorld[1] - floorY;
  if (!Number.isFinite(relBy) || relBy < 0.18) return null;

  const tripod = new MeshBuilder();

  // 1. Tilted QR clamp + thumb knob + ball-head neck stem (in housing frame so it
  //    mates flush with the tilted 1/4"-20 QR plate and enters the ball cleanly).
  tripod.setFrame(hFrame);
  const yBasis = { u: [1, 0, 0], v: [0, 0, -1], w: [0, 1, 0] };
  const [qx, qy, qz] = qrBottomLocal;
  addRoundedRectPrism(tripod, [qx, 0, qz], yBasis, qy - 0.0075, qy + 0.0008, 0.045, 0.045, 0.003, 0.0008, 2, MAT.tripodCast);
  // Small QR clamp locking knob on -X side.
  addCylinderBetween(tripod, [qx - 0.022, qy - 0.0035, qz], [qx - 0.030, qy - 0.0035, qz], 0.0034, 0.0034, 10, MAT.gunmetal);
  addCylinderBetween(tripod, [qx - 0.030, qy - 0.0035, qz], [qx - 0.037, qy - 0.0035, qz], 0.0066, 0.0060, 12, MAT.gunmetal);
  // Machined neck stem into the ball sphere center.
  addCylinderBetween(tripod, [qx, qy - 0.023, qz], [qx, qy - 0.006, qz], 0.0086, 0.0096, 16, MAT.ballChrome, false, false);

  // Switch to world space: everything below the ball center is strictly vertical.
  tripod.setFrame(null);
  const cx = ballCenterWorld[0];
  const by = ballCenterWorld[1];
  const cz = ballCenterWorld[2];

  // Radial outward direction from stage origin (0, 0, 0) in XZ plane.
  // If seated right on the origin, fall back to the housing's horizontal rear (+Z).
  const radLen = Math.hypot(cx, cz);
  let outDir;
  if (radLen > 1e-6) {
    outDir = [cx / radLen, 0, cz / radLen];
  } else {
    const hb = applyFrameDir(hFrame, [0, 0, 1]);
    const hbLen = Math.hypot(hb[0], hb[2]);
    outDir = hbLen > 1e-6 ? [hb[0] / hbLen, 0, hb[2] / hbLen] : [0, 0, 1];
  }
  // Tangent pointing in increasing-azimuth direction (matches camera +X right:
  // for outDir = (sin az, 0, cos az), sideDir = (cos az, 0, -sin az) = up x outDir).
  const sideDir = [outDir[2], 0, -outDir[0]];

  // 2. Ball-head sphere + socket cup + sensor-colored mount collar + panning base.
  addSphere(tripod, [cx, by, cz], 0.0192, 18, 12, MAT.ballChrome);

  addLathe(
    tripod,
    [cx, by, cz],
    [0, 1, 0],
    [
      { r: 0.0, z: -0.056, mat: MAT.tripodCast },
      { r: 0.031, z: -0.056, mat: MAT.tripodCast },
      { r: 0.031, z: -0.051, mat: MAT.gunmetal },
      { r: 0.0285, z: -0.049, mat: MAT.gunmetal },
      { r: 0.0285, z: -0.042, mat: MAT.tripodCast },
      // Recessed groove for glowing sensor-ID collar ring
      { r: 0.0242, z: -0.041, mat: MAT.seamDark },
      { r: 0.0242, z: -0.0355, mat: MAT.seamDark },
      { r: 0.0262, z: -0.0345, mat: MAT.tripodCast },
      { r: 0.0256, z: -0.002, mat: MAT.tripodCast },
      { r: 0.0242, z: 0.0045, mat: MAT.gunmetal },
      { r: 0.0202, z: 0.0045, mat: MAT.gunmetal },
      { r: 0.0194, z: 0.001, mat: MAT.seamDark },
      { r: 0.0185, z: -0.012, mat: MAT.seamDark },
    ],
    22,
    MAT.tripodCast,
  );

  // Crisp sensor-colored mount accent collar ring (360-deg legible from 5 m away).
  emissiveMb.setFrame(null);
  addLathe(
    emissiveMb,
    [cx, by, cz],
    [0, 1, 0],
    [
      { r: 0.0244, z: -0.0406 },
      { r: 0.0266, z: -0.0400 },
      { r: 0.0266, z: -0.0365 },
      { r: 0.0244, z: -0.0359 },
    ],
    22,
    matAccentRing,
  );

  // Main ball-head locking knob (+sideDir, angled slightly forward for crisp silhouette).
  const knobDir = v3Norm(v3Add(v3Scale(sideDir, 0.92), v3Scale(outDir, 0.39)));
  const knobBase = [cx, by - 0.016, cz];
  addLathe(
    tripod,
    v3Add(knobBase, v3Scale(knobDir, 0.023)),
    knobDir,
    [
      { r: 0.0052, z: 0.0, mat: MAT.gunmetal },
      { r: 0.0052, z: 0.009, mat: MAT.gunmetal },
      { r: 0.0128, z: 0.0105, mat: MAT.gunmetal },
      { r: 0.0136, z: 0.0125, mat: MAT.rubber },
      { r: 0.0136, z: 0.0235, mat: MAT.rubber },
      { r: 0.0122, z: 0.0255, mat: MAT.gunmetal },
      { r: 0.0, z: 0.0255, mat: MAT.gunmetal },
    ],
    14,
    MAT.gunmetal,
  );

  // Secondary smaller pan-lock knob.
  const panDir = v3Norm(v3Add(v3Scale(sideDir, -0.78), v3Scale(outDir, 0.62)));
  addLathe(
    tripod,
    v3Add([cx, by - 0.045, cz], v3Scale(panDir, 0.026)),
    panDir,
    [
      { r: 0.0038, z: 0.0, mat: MAT.gunmetal },
      { r: 0.0038, z: 0.007, mat: MAT.gunmetal },
      { r: 0.0082, z: 0.0085, mat: MAT.gunmetal },
      { r: 0.0082, z: 0.0165, mat: MAT.gunmetal },
      { r: 0.0068, z: 0.0180, mat: MAT.gunmetal },
      { r: 0.0, z: 0.0180, mat: MAT.gunmetal },
    ],
    12,
    MAT.gunmetal,
  );

  // 3. Vertical center column, collar lock, spider crown, and mid-level spreader hub.
  // Matches kinect_hologram_sim identically at standard ~1.24 m height (floorY = 0),
  // while scaling gracefully across low (0.35 m) and tall (2.4 m) live placements.
  const maxCrown = Math.max(0.96, Math.min(1.65, relBy * 0.76));
  const crownDrop = relBy >= 0.24 ? 0.16 : 0.12;
  const crownRel = Math.max(0.065, Math.min(maxCrown, relBy - crownDrop));
  const spreaderRel = crownRel <= 0.96 ? Math.min(0.56, crownRel * 0.585) : crownRel * (0.56 / 0.96);
  const colBottomRel = Math.min(
    Math.max(0.03, spreaderRel - 0.025),
    Math.max(0.18, spreaderRel - 0.065),
  );
  const crownY = floorY + crownRel;
  const spreaderY = floorY + spreaderRel;
  const colBottomY = floorY + colBottomRel;

  addCylinderBetween(tripod, [cx, colBottomY, cz], [cx, by - 0.054, cz], 0.0145, 0.0145, 16, MAT.tripodTube, false, false);
  // Bottom end-cap / ballast hook collar.
  addLathe(
    tripod,
    [cx, colBottomY, cz],
    [0, 1, 0],
    [
      { r: 0.0, z: -0.016 },
      { r: 0.011, z: -0.016 },
      { r: 0.0165, z: -0.009 },
      { r: 0.0165, z: 0.006 },
      { r: 0.0145, z: 0.008 },
    ],
    14,
    MAT.gunmetal,
  );

  // Center-column twist collar lock + spider crown casting.
  addLathe(
    tripod,
    [cx, crownY, cz],
    [0, 1, 0],
    [
      { r: 0.0145, z: -0.028, mat: MAT.tripodCast },
      { r: 0.036, z: -0.026, mat: MAT.tripodCast },
      { r: 0.044, z: -0.012, mat: MAT.tripodCast },
      { r: 0.042, z: 0.018, mat: MAT.tripodCast },
      { r: 0.032, z: 0.030, mat: MAT.gunmetal },
      { r: 0.0225, z: 0.032, mat: MAT.gunmetal },
      { r: 0.0235, z: 0.038, mat: MAT.rubber },
      { r: 0.0235, z: 0.058, mat: MAT.rubber },
      { r: 0.0215, z: 0.064, mat: MAT.gunmetal },
      { r: 0.0145, z: 0.066, mat: MAT.gunmetal },
    ],
    20,
    MAT.tripodCast,
  );

  // Mid-level spreader center ring.
  addLathe(
    tripod,
    [cx, spreaderY, cz],
    [0, 1, 0],
    [
      { r: 0.0145, z: -0.020, mat: MAT.tripodCast },
      { r: 0.025, z: -0.017, mat: MAT.tripodCast },
      { r: 0.0265, z: 0.012, mat: MAT.tripodCast },
      { r: 0.0215, z: 0.018, mat: MAT.gunmetal },
      { r: 0.0215, z: 0.030, mat: MAT.gunmetal },
      { r: 0.0145, z: 0.033, mat: MAT.gunmetal },
    ],
    18,
    MAT.tripodCast,
  );

  // 4. Three splayed two-stage telescoping legs:
  //    Leg 0 = radially outward (180 deg from inward, carries cables).
  //    Legs 1 & 2 = +-120 deg from outward (= +-60 deg from inward).
  const footRadius = crownRel < 0.40
    ? clamp(crownRel * 0.9, 0.16, 0.36)
    : crownRel <= 0.96
      ? 0.36
      : clamp(0.36 + (crownRel - 0.96) * 0.28, 0.36, 0.56);
  const pivotY = crownY - 0.004;
  const ankleY = floorY + 0.022;
  const legAngles = [0, TWO_PI / 3, -TWO_PI / 3];
  let outerLeg = null;

  for (let li = 0; li < 3; li++) {
    const a = legAngles[li];
    const ca = Math.cos(a);
    const sa = Math.sin(a);
    const dir = [
      outDir[0] * ca + sideDir[0] * sa,
      0,
      outDir[2] * ca + sideDir[2] * sa,
    ];
    // Right-handed basis: u x v = (dir[2], 0, -dir[0]) x (0, 1, 0) = dir = w.
    const lugBasis = { u: [dir[2], 0, -dir[0]], v: [0, 1, 0], w: dir };

    // Spider crown radial clevis lug + brushed-gunmetal pivot bolt.
    const lugCenter = [cx + dir[0] * 0.044, pivotY, cz + dir[2] * 0.044];
    addBox(tripod, lugCenter, [0.028, 0.036, 0.034], MAT.tripodCast, lugBasis);
    const pTop = [cx + dir[0] * 0.052, pivotY, cz + dir[2] * 0.052];
    addCylinderBetween(
      tripod,
      v3Add(pTop, v3Scale(lugBasis.u, -0.0165)),
      v3Add(pTop, v3Scale(lugBasis.u, 0.0165)),
      0.0052,
      0.0052,
      10,
      MAT.gunmetal,
    );

    const pFoot = [cx + dir[0] * footRadius, floorY, cz + dir[2] * footRadius];
    const pAnkle = [pFoot[0], ankleY, pFoot[2]];
    const legVec = v3Sub(pAnkle, pTop);
    const legLen = Math.max(v3Len(legVec), 1e-6);
    const legDir = v3Scale(legVec, 1 / legLen);

    // Upper & lower telescoping tubes.
    const pMid = v3Lerp(pTop, pAnkle, 0.50);
    addCylinderBetween(tripod, pTop, pMid, 0.0132, 0.0132, 14, MAT.tripodTube, true, false);
    addCylinderBetween(tripod, pMid, pAnkle, 0.0098, 0.0098, 12, MAT.tripodTube, false, true);

    // Twist-lock collar around mid-leg transition.
    const lockStart = v3Lerp(pTop, pAnkle, 0.465);
    addLathe(
      tripod,
      lockStart,
      legDir,
      [
        { r: 0.0132, z: 0.0, mat: MAT.gunmetal },
        { r: 0.0168, z: 0.004, mat: MAT.gunmetal },
        { r: 0.0168, z: 0.011, mat: MAT.rubber },
        { r: 0.0180, z: 0.013, mat: MAT.rubber },
        { r: 0.0180, z: 0.048, mat: MAT.rubber },
        { r: 0.0164, z: 0.050, mat: MAT.gunmetal },
        { r: 0.0164, z: 0.057, mat: MAT.gunmetal },
        { r: 0.0098, z: 0.062, mat: MAT.gunmetal },
      ],
      14,
      MAT.gunmetal,
    );

    // Mid-level spreader clamp + strut.
    const tSpread = clamp((pivotY - spreaderY) / Math.max(1e-3, pivotY - ankleY), 0.25, 0.44);
    const pClamp = v3Lerp(pTop, pAnkle, tSpread);
    addCylinderBetween(
      tripod,
      v3Add(pClamp, v3Scale(legDir, -0.012)),
      v3Add(pClamp, v3Scale(legDir, 0.012)),
      0.0162,
      0.0162,
      12,
      MAT.tripodCast,
    );
    const pHub = [cx + dir[0] * 0.022, spreaderY, cz + dir[2] * 0.022];
    const pStrutEnd = v3Add(pClamp, v3Scale(dir, -0.010));
    addCylinderBetween(tripod, pHub, pStrutEnd, 0.0058, 0.0058, 10, MAT.tripodTube, false, false);
    addCylinderBetween(tripod, pHub, v3Lerp(pHub, pStrutEnd, 0.14), 0.0074, 0.0074, 10, MAT.gunmetal);
    addCylinderBetween(tripod, v3Lerp(pHub, pStrutEnd, 0.86), pStrutEnd, 0.0074, 0.0074, 10, MAT.gunmetal);

    // Beveled rubber foot resting strictly flush on y = 0.0000 m + domed swivel ferrule.
    addLathe(
      tripod,
      pFoot,
      [0, 1, 0],
      [
        { r: 0.0, z: 0.0, mat: MAT.rubber },
        { r: 0.0215, z: 0.0, mat: MAT.rubber },
        { r: 0.0235, z: 0.0045, mat: MAT.rubber },
        { r: 0.0200, z: 0.0155, mat: MAT.rubber },
        { r: 0.0152, z: 0.0245, mat: MAT.rubber },
        { r: 0.0130, z: 0.0285, mat: MAT.gunmetal, smooth: true },
        { r: 0.0090, z: 0.0320, mat: MAT.gunmetal, smooth: true },
        { r: 0.0, z: 0.0332, mat: MAT.gunmetal },
      ],
      16,
      MAT.rubber,
    );

    // Two subtle cable-management clips on the outer leg.
    if (li === 0) {
      for (const tc of [0.20, 0.72]) {
        const pc = v3Lerp(pTop, pAnkle, tc);
        const cr = tc < 0.5 ? 0.0160 : 0.0128;
        addCylinderBetween(
          tripod,
          v3Add(pc, v3Scale(legDir, -0.009)),
          v3Add(pc, v3Scale(legDir, 0.009)),
          cr,
          cr,
          12,
          MAT.rubber,
        );
      }
      outerLeg = {
        pTop,
        pAnkle,
        pFoot,
        outDir,
        sideDir,
        azimuthRad: Math.atan2(cx, cz),
      };
    }
  }

  return { tripod, outerLeg };
}

// --- Daisy-chained 3.5 mm sync cables & USB-C/power floor-drop coils ---

function legSurfacePoint(leg, t, sideOffset, outOffset) {
  const p = v3Lerp(leg.pTop, leg.pAnkle, t);
  return [
    p[0] + leg.sideDir[0] * sideOffset + leg.outDir[0] * outOffset,
    p[1],
    p[2] + leg.sideDir[2] * sideOffset + leg.outDir[2] * outOffset,
  ];
}

function buildRigCables(rigInfos, opts = {}) {
  const {
    floorY = 0,
    includeUsb = true,
    arcRadius = null,
    addMissingPlugs = false,
  } = opts;
  const cables = new MeshBuilder();
  const syncR = 0.0045;
  const usbR = 0.0038;
  const floorSyncY = floorY + syncR + 0.0001;
  const floorUsbY = floorY + usbR + 0.0001;

  // 1. Daisy-chained 3.5 mm sync cables: K_i SYNC OUT -> K_{i+1} SYNC IN.
  for (let i = 0; i + 1 < rigInfos.length; i++) {
    const a = rigInfos[i];
    const b = rigInfos[i + 1];
    if (!a || !b || !a.outerLeg || !b.outerLeg) continue;
    const syncOutTip = a.syncOutTipWorld || (addMissingPlugs ? a.syncOutSocketTipWorld : null);
    const syncInTip = b.syncInTipWorld || (addMissingPlugs ? b.syncInSocketTipWorld : null);
    if (!syncOutTip || !syncInTip) continue;

    if (addMissingPlugs && !a.syncOutPlugged && a.hFrame) {
      cables.setFrame(a.hFrame);
      addSyncPlug(cables, SYNC_OUT_X);
      cables.setFrame(null);
    }
    if (addMissingPlugs && !b.syncInPlugged && b.hFrame) {
      cables.setFrame(b.hFrame);
      addSyncPlug(cables, SYNC_IN_X);
      cables.setFrame(null);
    }

    const azA = a.outerLeg.azimuthRad;
    const azB = b.outerLeg.azimuthRad;
    let dAz = ((azB - azA) % TWO_PI + TWO_PI) % TWO_PI;
    if (dAz > Math.PI) dAz -= TWO_PI;
    const dirSign = dAz >= 0 ? 1 : -1;

    const ctrl = [];
    // Exit K_a SYNC OUT boot smoothly along housing +Z (2 mm overlap inside boot).
    ctrl.push(v3Add(syncOutTip, v3Scale(a.hBackWorld, -0.002)));
    ctrl.push(v3Add(syncOutTip, v3Scale(a.hBackWorld, 0.018)));
    ctrl.push(
      v3Add(
        v3Add(syncOutTip, v3Scale(a.hBackWorld, 0.044)),
        [0, -0.016, 0],
      ),
    );
    ctrl.push(
      v3Add(
        v3Add(syncOutTip, v3Scale(a.hBackWorld, 0.060)),
        [0, -0.056, 0],
      ),
    );
    // Gentle slack drape toward K_a outer leg (side facing K_b).
    const aTopGuide = legSurfacePoint(a.outerLeg, 0.04, dirSign * 0.022, 0.014);
    ctrl.push([
      (ctrl[ctrl.length - 1][0] + aTopGuide[0]) * 0.5 + a.outerLeg.outDir[0] * 0.018,
      (ctrl[ctrl.length - 1][1] + aTopGuide[1]) * 0.5,
      (ctrl[ctrl.length - 1][2] + aTopGuide[2]) * 0.5 + a.outerLeg.outDir[2] * 0.018,
    ]);
    // Down K_a outer leg, stepping slightly clear of the mid-leg twist-lock collar.
    const legStations = [
      [0.06, 0.020, 0.010],
      [0.20, 0.019, 0.009],
      [0.36, 0.021, 0.010],
      [0.50, 0.024, 0.012],
      [0.64, 0.019, 0.009],
      [0.72, 0.017, 0.008],
      [0.86, 0.022, 0.006],
      [0.94, 0.036, 0.000],
    ];
    for (const [t, so, oo] of legStations) {
      ctrl.push(legSurfacePoint(a.outerLeg, t, dirSign * so, oo));
    }

    // Smooth touchdown beside K_a's outer rubber foot onto a clean floor arc
    // (or direct floor run when two sensors share nearly the same azimuth or sit near origin).
    const footRadA = Math.hypot(a.outerLeg.pFoot[0], a.outerLeg.pFoot[2]);
    const footRadB = Math.hypot(b.outerLeg.pFoot[0], b.outerLeg.pFoot[2]);
    const touchdownA = [
      a.outerLeg.pFoot[0] + a.outerLeg.sideDir[0] * dirSign * 0.075 - a.outerLeg.outDir[0] * 0.03,
      floorSyncY + 0.012,
      a.outerLeg.pFoot[2] + a.outerLeg.sideDir[2] * dirSign * 0.075 - a.outerLeg.outDir[2] * 0.03,
    ];
    const touchdownB = [
      b.outerLeg.pFoot[0] - b.outerLeg.sideDir[0] * dirSign * 0.075 - b.outerLeg.outDir[0] * 0.03,
      floorSyncY + 0.012,
      b.outerLeg.pFoot[2] - b.outerLeg.sideDir[2] * dirSign * 0.075 - b.outerLeg.outDir[2] * 0.03,
    ];
    ctrl.push(touchdownA);

    if (footRadA >= 0.45 && footRadB >= 0.45 && Math.abs(dAz) >= 0.08) {
      const arcR = arcRadius != null
        ? arcRadius
        : Math.max(0.45, 0.5 * (footRadA + footRadB) - 0.14);
      const marginRad = Math.min(Math.abs(dAz) * 0.14, (4.2 * Math.PI) / 180);
      const nArc = 16;
      for (let k = 0; k <= nArc; k++) {
        const u = k / nArc;
        const az = azA + dirSign * marginRad + u * (dAz - 2 * dirSign * marginRad);
        // Blend smoothly from near outer foot radius into the clean perimeter arc.
        const blendA = 1 - smoothstep(0, 0.16, u);
        const blendB = smoothstep(0.84, 1, u);
        const r = arcR + (footRadA - 0.07 - arcR) * blendA + (footRadB - 0.07 - arcR) * blendB;
        ctrl.push([r * Math.sin(az), floorSyncY, r * Math.cos(az)]);
      }
    } else {
      const nSpan = 8;
      for (let k = 1; k < nSpan; k++) {
        const u = k / nSpan;
        ctrl.push([
          touchdownA[0] + (touchdownB[0] - touchdownA[0]) * u,
          floorSyncY,
          touchdownA[2] + (touchdownB[2] - touchdownA[2]) * u,
        ]);
      }
    }

    // Lift off floor beside K_b's outer rubber foot (side facing K_a = -dirSign).
    ctrl.push(touchdownB);

    // Climb up K_b outer leg.
    for (let s = legStations.length - 1; s >= 0; s--) {
      const [t, so, oo] = legStations[s];
      ctrl.push(legSurfacePoint(b.outerLeg, t, -dirSign * so, oo));
    }

    // Gentle slack drape into K_b SYNC IN boot (slightly wider outward loop to clear USB-C).
    const bDrop = v3Add(
      v3Add(syncInTip, v3Scale(b.hBackWorld, 0.072)),
      [0, -0.058, 0],
    );
    const bTopGuide = legSurfacePoint(b.outerLeg, 0.04, -dirSign * 0.022, 0.014);
    ctrl.push([
      (bDrop[0] + bTopGuide[0]) * 0.5 + b.outerLeg.outDir[0] * 0.032,
      (bDrop[1] + bTopGuide[1]) * 0.5,
      (bDrop[2] + bTopGuide[2]) * 0.5 + b.outerLeg.outDir[2] * 0.032,
    ]);
    ctrl.push(bDrop);
    ctrl.push(
      v3Add(
        v3Add(syncInTip, v3Scale(b.hBackWorld, 0.052)),
        [0, -0.016, 0],
      ),
    );
    ctrl.push(v3Add(syncInTip, v3Scale(b.hBackWorld, 0.020)));
    ctrl.push(v3Add(syncInTip, v3Scale(b.hBackWorld, -0.002)));

    const nCtrl = ctrl.length;
    const sampled = sampleCentripetalCatmullRom(ctrl, (p1, p2, idx) => {
      if (idx < 4 || idx >= nCtrl - 5) return 5; // silky bend leaving rear strain-relief boots
      const d = v3Len(v3Sub(p2, p1));
      return clamp(Math.ceil(d / 0.085), 2, 5);
    });
    for (let k = 0; k < sampled.length; k++) {
      if (sampled[k][1] < floorSyncY) sampled[k][1] = floorSyncY;
    }
    addTube(cables, sampled, syncR, 8, MAT.syncCable, {
      capStart: true,
      capEnd: true,
      minY: floorY,
    });
  }

  // 2. USB-C / power cable dropping down the back spine of each outer leg to a neat
  //    flat floor coil and low-profile stage floor-drop grommet.
  if (includeUsb) {
    for (const info of rigInfos) {
      if (!info || !info.outerLeg || !info.usbBootTipWorld) continue;
      const leg = info.outerLeg;
      const ctrl = [];
      ctrl.push(v3Add(info.usbBootTipWorld, v3Scale(info.hBackWorld, -0.002)));
      ctrl.push(v3Add(info.usbBootTipWorld, v3Scale(info.hBackWorld, 0.016)));
      ctrl.push(
        v3Add(
          v3Add(info.usbBootTipWorld, v3Scale(info.hBackWorld, 0.036)),
          [0, -0.018, 0],
        ),
      );
      ctrl.push(
        v3Add(
          v3Add(info.usbBootTipWorld, v3Scale(info.hBackWorld, 0.046)),
          [0, -0.060, 0],
        ),
      );
      const topSpine = legSurfacePoint(leg, 0.05, -0.002, 0.020);
      ctrl.push([
        (ctrl[ctrl.length - 1][0] + topSpine[0]) * 0.5 + leg.outDir[0] * 0.006,
        (ctrl[ctrl.length - 1][1] + topSpine[1]) * 0.5,
        (ctrl[ctrl.length - 1][2] + topSpine[2]) * 0.5 + leg.outDir[2] * 0.006,
      ]);

      const spineStations = [
        [0.06, 0.0, 0.020],
        [0.20, 0.0, 0.019],
        [0.36, 0.0, 0.020],
        [0.50, 0.0, 0.024],
        [0.64, 0.0, 0.019],
        [0.72, 0.0, 0.017],
        [0.86, 0.0, 0.022],
        [0.94, 0.0, 0.036],
      ];
      for (const [t, so, oo] of spineStations) {
        ctrl.push(legSurfacePoint(leg, t, so, oo));
      }

      // Smooth tangential curve behind the outer rubber foot into a neat flat spiral coil.
      const coilCenter = [
        leg.pFoot[0] + leg.outDir[0] * 0.148,
        floorY,
        leg.pFoot[2] + leg.outDir[2] * 0.148,
      ];
      const coilOuterR = 0.072;
      ctrl.push([
        leg.pFoot[0] + leg.outDir[0] * 0.058 - leg.sideDir[0] * 0.030,
        floorUsbY + 0.014,
        leg.pFoot[2] + leg.outDir[2] * 0.058 - leg.sideDir[2] * 0.030,
      ]);
      ctrl.push([
        leg.pFoot[0] + leg.outDir[0] * 0.074 - leg.sideDir[0] * 0.034,
        floorUsbY,
        leg.pFoot[2] + leg.outDir[2] * 0.074 - leg.sideDir[2] * 0.034,
      ]);

      // Spiral starts slightly on the -sideDir foot-facing arc and winds smoothly inward.
      const nCoil = 20;
      const totalTurns = 1.45;
      const startTheta = Math.PI + 0.22;
      for (let k = 0; k <= nCoil; k++) {
        const u = k / nCoil;
        const theta = startTheta - u * totalTurns * TWO_PI;
        const rho = coilOuterR - u * 0.026; // ~18 mm/turn > 2 * 3.8 mm cable diameter
        const co = Math.cos(theta);
        const si = Math.sin(theta);
        ctrl.push([
          coilCenter[0] + (leg.outDir[0] * co + leg.sideDir[0] * si) * rho,
          floorUsbY,
          coilCenter[2] + (leg.outDir[2] * co + leg.sideDir[2] * si) * rho,
        ]);
      }
      // Spiral tail gracefully into the center floor-drop grommet.
      const baseEndTheta = startTheta - totalTurns * TWO_PI;
      for (const [dTh, rho] of [[0.65, 0.035], [1.35, 0.022], [2.05, 0.011]]) {
        const th = baseEndTheta - dTh;
        ctrl.push([
          coilCenter[0] + (leg.outDir[0] * Math.cos(th) + leg.sideDir[0] * Math.sin(th)) * rho,
          floorUsbY,
          coilCenter[2] + (leg.outDir[2] * Math.cos(th) + leg.sideDir[2] * Math.sin(th)) * rho,
        ]);
      }
      ctrl.push([coilCenter[0], floorUsbY, coilCenter[2]]);

      const sampled = sampleCentripetalCatmullRom(ctrl, (p1, p2, idx) => {
        if (idx < 4) return 5;
        const d = v3Len(v3Sub(p2, p1));
        return clamp(Math.ceil(d / 0.055), 2, 4);
      });
      for (let k = 0; k < sampled.length; k++) {
        if (sampled[k][1] < floorUsbY) sampled[k][1] = floorUsbY;
      }
      addTube(cables, sampled, usbR, 8, MAT.usbCable, {
        capStart: true,
        capEnd: true,
        minY: floorY,
      });

      // Low-profile beveled floor-drop grommet puck sitting flush on y = floorY.
      addLathe(
        cables,
        coilCenter,
        [0, 1, 0],
        [
          { r: 0.0, z: 0.0, mat: MAT.floorGrommet },
          { r: 0.024, z: 0.0, mat: MAT.floorGrommet },
          { r: 0.022, z: 0.0045, mat: MAT.floorGrommet },
          { r: 0.014, z: 0.0085, mat: MAT.floorGrommet },
          { r: 0.008, z: 0.0085, mat: MAT.portCavity },
          { r: 0.0, z: 0.0070, mat: MAT.portCavity },
        ],
        16,
        MAT.floorGrommet,
      );
    }
  }

  return cables.toMeshData();
}

/**
 * Build world-space procedural meshes for a single dynamic/live Azure Kinect DK
 * sensor (1:1 housing, emissive optical accents, and optional grounded tripod).
 *
 * When `showTripod === 'auto'`, the tripod is built only when `calibrated` is
 * truthy, the pose is valid, `floorY + 0.35 <= pos.y <= floorY + 2.4`, and
 * `upDot = -depthOptY.y > 0.35`. Otherwise `tripod` is `null` and `hasTripod`
 * is `false` so uncalibrated, low, ceiling-mounted, or inverted cameras render
 * as a clean floating 1:1 DK housing.
 *
 * @param {object} sensorSpec
 * @param {{ showTripod?: 'auto' | boolean, floorY?: number, hasSyncIn?: boolean, hasSyncOut?: boolean }} [opts]
 */
export function buildSensorRigMesh(sensorSpec = {}, opts = {}) {
  const spec = sensorSpec || {};
  const {
    showTripod = 'auto',
    floorY = 0,
    hasSyncIn = Boolean(spec.hasSyncIn),
    hasSyncOut = Boolean(spec.hasSyncOut),
  } = opts || {};

  const safeFloorY = Number.isFinite(floorY) ? floorY : 0;
  const slotIndex = Number.isFinite(spec.slotIndex)
    ? spec.slotIndex
    : (Number.isFinite(Number(spec.sensorId)) ? Number(spec.sensorId) : 0);
  const sensorId = spec.sensorId !== undefined ? spec.sensorId : slotIndex;
  const id = spec.id || spec.label || `K${sensorId}`;
  const label = spec.label || id;
  const role = spec.role || (slotIndex === 0 ? 'Master' : `Sub ${slotIndex}`);
  const colorOverride = {
    color_rgb: (Array.isArray(spec.color_rgb) && spec.color_rgb.length === 3 && v3IsFinite(spec.color_rgb))
      ? spec.color_rgb
      : undefined,
    color_hex: typeof spec.color_hex === 'string' ? spec.color_hex : undefined,
  };
  const style = getSensorStyle(slotIndex, colorOverride);
  const tiltDeg = Number.isFinite(spec.internalDepthTiltDeg)
    ? spec.internalDepthTiltDeg
    : (Number.isFinite(spec.internal_depth_tilt_deg) ? spec.internal_depth_tilt_deg : DEFAULT_DEPTH_TILT_DEG);

  const rawPose = spec.depthToWorld ?? spec.extrinsics ?? null;
  const { frame: dFrame, valid: poseValid } = parsePoseToFrame(rawPose, DEFAULT_D2W_R);

  let hFrame;
  if (spec.housingToWorld) {
    const parsedH = parsePoseToFrame(spec.housingToWorld, [1, 0, 0, 0, 1, 0, 0, 0, 1]);
    hFrame = parsedH.valid ? parsedH.frame : deriveHousingFrame(dFrame, tiltDeg);
  } else if (spec.extrinsics && spec.extrinsics.housing_to_world_R) {
    const parsedH = sanitizeFrame(
      spec.extrinsics.housing_to_world_R,
      spec.extrinsics.housing_to_world_t_m || dFrame.t,
      [1, 0, 0, 0, 1, 0, 0, 0, 1],
    );
    hFrame = parsedH.valid ? parsedH.frame : deriveHousingFrame(dFrame, tiltDeg);
  } else {
    hFrame = deriveHousingFrame(dFrame, tiltDeg);
  }

  const colorOrigin = extractColorOriginInDepth(spec.colorToDepth, spec.extrinsics);
  const camLike = {
    id,
    color_rgb: style.srgb,
    color_hex: style.hex,
    internal_depth_tilt_deg: tiltDeg,
    extrinsics: colorOrigin ? { color_origin_in_depth_m: colorOrigin } : null,
  };

  const hBuilt = buildKinectHousing(camLike, hFrame, dFrame, hasSyncIn, hasSyncOut, slotIndex);
  const pos = [dFrame.t[0], dFrame.t[1], dFrame.t[2]];
  // Depth-optical +Y points down, so view +Y is -depthOptY = [-R[1], -R[4], -R[7]].
  const upDot = -dFrame.R[4];
  const calibrated = Boolean(spec.calibrated);
  const wantTripod = shouldBuildTripod(showTripod, calibrated, poseValid, pos[1], upDot, safeFloorY);

  const tBuilt = wantTripod
    ? buildStudioTripod(
        hFrame,
        hBuilt.qrBottomLocal,
        hBuilt.ballCenterWorld,
        hBuilt.emissive,
        hBuilt.matAccentRing,
        safeFloorY,
      )
    : null;
  const hasTripod = Boolean(tBuilt);

  const lensOrigin = pos.slice();
  const labelAnchor = hBuilt.labelAnchorWorld.slice();
  const hR = hFrame.R;
  const dR = dFrame.R;

  const cableInfo = {
    id,
    calibrated,
    hasTripod,
    floorY: safeFloorY,
    hFrame,
    hBackWorld: hBuilt.hBackWorld,
    usbBootTipWorld: hBuilt.usbBootTipWorld,
    syncInTipWorld: hBuilt.syncInTipWorld,
    syncOutTipWorld: hBuilt.syncOutTipWorld,
    syncInSocketTipWorld: hBuilt.syncInSocketTipWorld,
    syncOutSocketTipWorld: hBuilt.syncOutSocketTipWorld,
    syncInPlugged: hBuilt.syncInPlugged,
    syncOutPlugged: hBuilt.syncOutPlugged,
    outerLeg: tBuilt ? tBuilt.outerLeg : null,
  };

  return {
    id,
    housing: hBuilt.housing.toMeshData(),
    tripod: tBuilt ? tBuilt.tripod.toMeshData() : null,
    emissiveLens: hBuilt.emissive.toMeshData(),
    lensOrigin,
    labelAnchor,
    lensOriginWorld: lensOrigin.slice(),
    labelAnchorWorld: labelAnchor.slice(),
    hasTripod,
    meta: {
      sensorId,
      slotIndex,
      id,
      label,
      role,
      calibrated,
      poseValid,
      upDot,
      floorY: safeFloorY,
      colorHex: style.hex,
      colorRgb: style.srgb.slice(),
      colorLin: style.linear.slice(),
      depthToWorld: { R: dR.slice(), t: pos.slice() },
      housingToWorld: { R: hR.slice(), t: hFrame.t.slice() },
      dFwd: v3Norm([dR[2], dR[5], dR[8]], [0, 0, -1]),
      hRight: v3Norm([hR[0], hR[3], hR[6]], [1, 0, 0]),
      hUp: v3Norm([hR[1], hR[4], hR[7]], [0, 1, 0]),
      hBack: v3Norm([hR[2], hR[5], hR[8]], [0, 0, 1]),
      cableInfo,
    },
  };
}

/**
 * Build daisy-chained 3.5 mm sync cables between consecutive calibrated,
 * tripod-mounted sensors when at least 2 qualify. Accepts either outputs of
 * `buildSensorRigMesh` or raw `sensorSpec` objects. Returns a 12-float PBR
 * `MeshData` or `null` when fewer than 2 sensors qualify.
 *
 * @param {Array<object>} sensorEntries
 * @param {{ floorY?: number, includeUsb?: boolean, arcRadius?: number | null }} [opts]
 */
export function buildSyncCables(sensorEntries, opts = {}) {
  if (!Array.isArray(sensorEntries) || sensorEntries.length < 2) return null;
  const { floorY = null, includeUsb = false, arcRadius = null } = opts || {};

  const infos = [];
  for (let i = 0; i < sensorEntries.length; i++) {
    const entry = sensorEntries[i];
    if (!entry) continue;
    if (entry.meta && entry.meta.cableInfo) {
      const ci = entry.meta.cableInfo;
      if (entry.hasTripod && ci.calibrated && ci.outerLeg) infos.push(ci);
    } else if (entry.outerLeg && entry.hBackWorld) {
      if (entry.calibrated !== false) infos.push(entry);
    } else if (entry.calibrated) {
      const built = buildSensorRigMesh(entry, {
        showTripod: 'auto',
        floorY: Number.isFinite(floorY) ? floorY : 0,
      });
      if (built.hasTripod && built.meta.cableInfo.outerLeg) {
        infos.push(built.meta.cableInfo);
      }
    }
  }

  if (infos.length < 2) return null;
  const resolvedFloorY = Number.isFinite(floorY)
    ? floorY
    : (Number.isFinite(infos[0].floorY) ? infos[0].floorY : 0);
  const mesh = buildRigCables(infos, {
    floorY: resolvedFloorY,
    includeUsb,
    arcRadius,
    addMissingPlugs: true,
  });
  return mesh.indices.length > 0 ? mesh : null;
}

/**
 * Return static studio stage/ring/marker PBR meshes.
 * In kinect_hologram_sim the basalt studio floor, calibration rings, and
 * contact AO are rendered procedurally by the floor shader, so this returns [].
 */
export function buildStageMeshes() {
  return [];
}

/**
 * Build world-space procedural meshes for all Azure Kinect DK sensors (0..N),
 * their studio tripods, active emissive optical accents, and daisy-chained cables.
 *
 * @param {object} calibration Parsed calibration.json object.
 * @param {{ floorY?: number, showTripod?: 'auto' | boolean }} [opts]
 * @returns {{
 *   cameras: Array<{
 *     id: string,
 *     housing: { vertices: Float32Array, indices: Uint32Array, strideFloats: number },
 *     tripod: { vertices: Float32Array, indices: Uint32Array, strideFloats: number } | null,
 *     emissiveLens: { vertices: Float32Array, indices: Uint32Array, strideFloats: number },
 *     labelAnchorWorld: number[],
 *     lensOriginWorld: number[],
 *     hasTripod: boolean,
 *   }>,
 *   cables: { vertices: Float32Array, indices: Uint32Array, strideFloats: number },
 * }}
 */
export function buildSceneRigMeshes(calibration, opts = {}) {
  const cams = (calibration && Array.isArray(calibration.cameras)) ? calibration.cameras : [];
  if (cams.length === 0) {
    return { cameras: [], cables: emptyMeshData() };
  }
  const floorY = Number.isFinite(opts.floorY) ? opts.floorY : 0;
  const showTripod = opts.showTripod !== undefined ? opts.showTripod : 'auto';

  // Determine daisy-chain order by sync_delay_usec (preserving input order on ties).
  const chainOrder = cams
    .map((c, idx) => ({ idx, delay: (c && c.sync_delay_usec) ?? idx * 160 }))
    .sort((a, b) => a.delay - b.delay || a.idx - b.idx)
    .map((e) => e.idx);

  const chainRank = new Array(cams.length).fill(0);
  chainOrder.forEach((camIdx, rank) => {
    chainRank[camIdx] = rank;
  });

  const outCameras = new Array(cams.length);
  const rigInfosByIdx = new Array(cams.length);

  for (let i = 0; i < cams.length; i++) {
    const cam = cams[i] || {};
    const ext = cam.extrinsics || {};
    const tiltDeg = Number.isFinite(cam.internal_depth_tilt_deg)
      ? cam.internal_depth_tilt_deg
      : DEFAULT_DEPTH_TILT_DEG;
    const { frame: dFrame, valid: poseValid } = sanitizeFrame(
      ext.depth_to_world_R,
      ext.depth_to_world_t_m,
      DEFAULT_D2W_R,
    );
    let hFrame;
    if (ext.housing_to_world_R) {
      const ph = sanitizeFrame(
        ext.housing_to_world_R,
        ext.housing_to_world_t_m || dFrame.t,
        [1, 0, 0, 0, 1, 0, 0, 0, 1],
      );
      hFrame = ph.valid ? ph.frame : deriveHousingFrame(dFrame, tiltDeg);
    } else {
      hFrame = deriveHousingFrame(dFrame, tiltDeg);
    }

    const rank = chainRank[i];
    const hasSyncIn = rank > 0;
    const hasSyncOut = rank < cams.length - 1;

    const hBuilt = buildKinectHousing(cam, hFrame, dFrame, hasSyncIn, hasSyncOut, i);
    const upDot = -dFrame.R[4];
    const wantTripod = shouldBuildTripod(showTripod, true, poseValid, dFrame.t[1], upDot, floorY);
    const tBuilt = wantTripod
      ? buildStudioTripod(
          hFrame,
          hBuilt.qrBottomLocal,
          hBuilt.ballCenterWorld,
          hBuilt.emissive,
          hBuilt.matAccentRing,
          floorY,
        )
      : null;

    const t = dFrame.t;
    const id = cam.id || `K${i}`;
    outCameras[i] = {
      id,
      housing: hBuilt.housing.toMeshData(),
      tripod: tBuilt ? tBuilt.tripod.toMeshData() : null,
      emissiveLens: hBuilt.emissive.toMeshData(),
      labelAnchorWorld: hBuilt.labelAnchorWorld,
      lensOriginWorld: [t[0], t[1], t[2]],
      hasTripod: Boolean(tBuilt),
    };

    rigInfosByIdx[i] = {
      id,
      hFrame,
      hBackWorld: hBuilt.hBackWorld,
      usbBootTipWorld: hBuilt.usbBootTipWorld,
      syncInTipWorld: hBuilt.syncInTipWorld,
      syncOutTipWorld: hBuilt.syncOutTipWorld,
      syncInSocketTipWorld: hBuilt.syncInSocketTipWorld,
      syncOutSocketTipWorld: hBuilt.syncOutSocketTipWorld,
      syncInPlugged: hBuilt.syncInPlugged,
      syncOutPlugged: hBuilt.syncOutPlugged,
      outerLeg: tBuilt ? tBuilt.outerLeg : null,
    };
  }

  const orderedRigInfos = chainOrder
    .map((idx) => rigInfosByIdx[idx])
    .filter((info) => info && info.outerLeg);

  // Preserve the exact 2.46 m perimeter arc for the ~2.18 m studio demo ring;
  // adapt automatically for smaller or larger 1..N rigs.
  const isDemoRing = orderedRigInfos.length >= 2 && orderedRigInfos.every((info) => {
    const r = Math.hypot(info.outerLeg.pFoot[0], info.outerLeg.pFoot[2]);
    return r >= 2.2 && r <= 2.9;
  });
  const cables = orderedRigInfos.length > 0
    ? buildRigCables(orderedRigInfos, {
        floorY,
        includeUsb: true,
        arcRadius: isDemoRing ? 2.46 : null,
      })
    : emptyMeshData();

  return { cameras: outCameras, cables };
}

// --- Brown-Conrady curved NFOV frustum geometry ---

function isXyValid(xyTable, u, v) {
  const W = xyTable.width;
  const H = xyTable.height;
  if (u < 0 || v < 0 || u >= W || v >= H) return false;
  const idx = v * W + u;
  if (xyTable.valid) {
    if (xyTable.valid[idx] === 0) return false;
  } else if (!(xyTable.xy[idx * 4 + 2] > 0.5)) {
    return false;
  }
  const x = xyTable.xy[idx * 4];
  const y = xyTable.xy[idx * 4 + 1];
  return (
    Number.isFinite(x) &&
    Number.isFinite(y) &&
    x * x + y * y <= MAX_FRUSTUM_RAY_RADIUS * MAX_FRUSTUM_RAY_RADIUS
  );
}

// Sample the exact normalized ray (x, y) at fractional pixel (uf, vf) using
// bilinear interpolation strictly across valid neighbors (eliminates edge stair-stepping).
function sampleValidXy(xyTable, uf, vf, fallbackU, fallbackV) {
  const W = xyTable.width;
  const xy = xyTable.xy;
  const u0 = Math.floor(uf);
  const v0 = Math.floor(vf);
  const fu = uf - u0;
  const fv = vf - v0;
  const candidates = [
    [u0, v0, (1 - fu) * (1 - fv)],
    [u0 + 1, v0, fu * (1 - fv)],
    [u0, v0 + 1, (1 - fu) * fv],
    [u0 + 1, v0 + 1, fu * fv],
  ];
  let sx = 0;
  let sy = 0;
  let sw = 0;
  for (let i = 0; i < 4; i++) {
    const [u, v, wt] = candidates[i];
    if (wt > 1e-6 && isXyValid(xyTable, u, v)) {
      const o = (v * W + u) * 4;
      sx += xy[o] * wt;
      sy += xy[o + 1] * wt;
      sw += wt;
    }
  }
  if (sw > 1e-6) return [sx / sw, sy / sw];
  if (isXyValid(xyTable, fallbackU, fallbackV)) {
    const o = (fallbackV * W + fallbackU) * 4;
    return [xy[o], xy[o + 1]];
  }
  return [0, 0];
}

// Trace a ray from (u0, v0) in normalized-image angle `theta` to the last valid pixel.
function tracePerimeterRay(xyTable, u0, v0, theta) {
  const W = xyTable.width;
  const H = xyTable.height;
  const hw = Math.max(1, (W - 1) * 0.5);
  const hh = Math.max(1, (H - 1) * 0.5);
  const du = Math.cos(theta) * hw;
  const dv = Math.sin(theta) * hh;
  const stepLenPx = Math.hypot(du, dv);
  const maxTu = du > 1e-9 ? (W - 1 - u0) / du : du < -1e-9 ? -u0 / du : Infinity;
  const maxTv = dv > 1e-9 ? (H - 1 - v0) / dv : dv < -1e-9 ? -v0 / dv : Infinity;
  const tMax = Math.max(0, Math.min(maxTu, maxTv));

  // Coarse march from inside out (~1 px step, capped for 4K grids) to handle any non-convexity cleanly.
  const nSteps = Math.min(1024, Math.max(1, Math.ceil(tMax * stepLenPx)));
  let lastValidT = 0;
  let firstInvalidT = -1;
  for (let s = 0; s <= nSteps; s++) {
    const t = (s / nSteps) * tMax;
    const u = clamp(Math.round(u0 + du * t), 0, W - 1);
    const v = clamp(Math.round(v0 + dv * t), 0, H - 1);
    if (isXyValid(xyTable, u, v)) {
      lastValidT = t;
      firstInvalidT = -1;
    } else if (firstInvalidT < 0) {
      firstInvalidT = t;
    }
  }

  // Refine boundary between lastValidT and the adjacent invalid point.
  let tBest = lastValidT;
  if (firstInvalidT > lastValidT) {
    let lo = lastValidT;
    let hi = Math.min(tMax, firstInvalidT);
    const refineIters = nSteps >= 1024 ? 8 : 6;
    for (let it = 0; it < refineIters; it++) {
      const mid = (lo + hi) * 0.5;
      const u = clamp(Math.round(u0 + du * mid), 0, W - 1);
      const v = clamp(Math.round(v0 + dv * mid), 0, H - 1);
      if (isXyValid(xyTable, u, v)) lo = mid;
      else hi = mid;
    }
    tBest = lo;
  }

  const uf = clamp(u0 + du * tBest, 0, W - 1);
  const vf = clamp(v0 + dv * tBest, 0, H - 1);
  const fu = clamp(Math.round(uf), 0, W - 1);
  const fv = clamp(Math.round(vf), 0, H - 1);
  const onBorder = tMax - tBest < 1.5 / stepLenPx;
  const [x, y] = sampleValidXy(xyTable, uf, vf, fu, fv);
  return { x, y, u: uf, v: vf, onBorder, theta };
}

function turningAngle(pts, i, span) {
  const n = pts.length;
  const a = pts[(i - span + n) % n];
  const b = pts[i];
  const c = pts[(i + span) % n];
  const v1x = b[0] - a[0];
  const v1y = b[1] - a[1];
  const v2x = c[0] - b[0];
  const v2y = c[1] - b[1];
  const l1 = Math.hypot(v1x, v1y);
  const l2 = Math.hypot(v2x, v2y);
  if (l1 <= EPS || l2 <= EPS) return 0;
  const d = clamp((v1x * v2x + v1y * v2y) / (l1 * l2), -1, 1);
  return Math.acos(d);
}

// Extract a smooth, corner-preserving ordered valid-perimeter loop (96 samples)
// plus the indices of the 8 chamfer/corner radial rays.
function extractValidPerimeter(xyTable, targetCount = 96) {
  const W = xyTable.width;
  const H = xyTable.height;
  let u0 = (W - 1) * 0.5;
  let v0 = (H - 1) * 0.5;
  if (!isXyValid(xyTable, Math.round(u0), Math.round(v0))) {
    let su = 0, sv = 0, cnt = 0;
    const step = Math.max(1, Math.floor(Math.min(W, H) / 64));
    for (let v = 0; v < H; v += step) {
      for (let u = 0; u < W; u += step) {
        if (isXyValid(xyTable, u, v)) {
          su += u;
          sv += v;
          cnt++;
        }
      }
    }
    if (cnt === 0) {
      return { pts: [], cornerIndices: [] };
    }
    u0 = su / cnt;
    v0 = sv / cnt;
  }

  // Fine scan to locate the exact chamfer/corner angles accurately.
  const fineN = 288;
  const fine = new Array(fineN);
  for (let i = 0; i < fineN; i++) {
    const th = (i / fineN) * TWO_PI;
    const s = tracePerimeterRay(xyTable, u0, v0, th);
    fine[i] = [s.x, s.y];
  }

  // Detect up to 2 sharp chamfer corners per quadrant using wide-chord turning angle
  // (immune to 1-pixel stair-stepping on diagonal mask edges).
  const fineTurn = new Float64Array(fineN);
  for (let i = 0; i < fineN; i++) {
    fineTurn[i] = turningAngle(fine, i, 7);
  }
  const qSize = fineN / 4;
  const cornerThetas = [];
  const minCornerSep = 8; // ~10 deg
  const cornerThresh = 0.28; // ~16 deg

  for (let q = 0; q < 4; q++) {
    const qStart = q * qSize;
    const peaks = [];
    for (let k = 4; k < qSize - 4; k++) {
      const idx = qStart + k;
      const val = fineTurn[idx];
      if (val < cornerThresh) continue;
      if (val >= fineTurn[idx - 1] && val >= fineTurn[idx + 1] &&
          val >= fineTurn[idx - 2] && val >= fineTurn[idx + 2]) {
        peaks.push({ idx, val });
      }
    }
    peaks.sort((a, b) => b.val - a.val);
    const chosen = [];
    for (const pk of peaks) {
      if (chosen.every((c) => Math.abs(c.idx - pk.idx) >= minCornerSep)) {
        chosen.push(pk);
        if (chosen.length === 2) break;
      }
    }
    chosen.sort((a, b) => a.idx - b.idx);
    if (chosen.length === 2) {
      cornerThetas.push((chosen[0].idx / fineN) * TWO_PI, (chosen[1].idx / fineN) * TWO_PI);
    } else if (chosen.length === 1) {
      // Pure rectangle fallback: include the corner and quadrant start midpoint later.
      cornerThetas.push((qStart / fineN) * TWO_PI, (chosen[0].idx / fineN) * TWO_PI);
    } else {
      // Smooth circular fallback: 2 symmetric angles per quadrant.
      cornerThetas.push(((q + 0.35) * Math.PI) / 2, ((q + 0.65) * Math.PI) / 2);
    }
  }
  cornerThetas.sort((a, b) => a - b);

  // Distribute `targetCount` samples across the 8 spans between the 8 anchor angles,
  // preserving every detected chamfer corner exactly.
  const nAnchors = cornerThetas.length; // 8
  const spans = new Array(nAnchors);
  let totalSpan = 0;
  for (let i = 0; i < nAnchors; i++) {
    const a0 = cornerThetas[i];
    const a1 = i + 1 < nAnchors ? cornerThetas[i + 1] : cornerThetas[0] + TWO_PI;
    spans[i] = Math.max(1e-4, a1 - a0);
    totalSpan += spans[i];
  }
  const counts = spans.map((sp) => Math.max(4, Math.round((sp / totalSpan) * targetCount)));
  let sumC = counts.reduce((acc, v) => acc + v, 0);
  while (sumC !== targetCount) {
    let best = 0;
    for (let i = 1; i < nAnchors; i++) {
      if (sumC < targetCount ? spans[i] / counts[i] > spans[best] / counts[best] : counts[i] > counts[best]) {
        best = i;
      }
    }
    counts[best] += sumC < targetCount ? 1 : -1;
    sumC += sumC < targetCount ? 1 : -1;
  }

  const samples = [];
  const cornerIndices = [];
  const isSharpCorner = new Uint8Array(targetCount);
  for (let i = 0; i < nAnchors; i++) {
    const a0 = cornerThetas[i];
    const c = counts[i];
    const startIdx = samples.length;
    cornerIndices.push(startIdx);
    const fineIdx = Math.round((a0 / TWO_PI) * fineN) % fineN;
    if (fineTurn[fineIdx] >= cornerThresh) isSharpCorner[startIdx] = 1;
    for (let s = 0; s < c; s++) {
      const th = (a0 + (s / c) * spans[i]) % TWO_PI;
      samples.push(tracePerimeterRay(xyTable, u0, v0, th));
    }
  }

  // Light corner-preserving smoothing on interior (non-border, e.g. chamfer mask)
  // samples to eliminate 1-pixel stair-stepping while keeping curved Brown-Conrady
  // edges and chamfer corners crisp.
  let pts = samples.map((s) => [s.x, s.y]);
  const n = pts.length;
  for (let pass = 0; pass < 3; pass++) {
    const next = new Array(n);
    for (let i = 0; i < n; i++) {
      const prev = pts[(i - 1 + n) % n];
      const cur = pts[i];
      const nxt = pts[(i + 1) % n];
      const w = isSharpCorner[i] ? 0.06 : samples[i].onBorder ? 0.04 : 0.42;
      next[i] = [
        cur[0] * (1 - w) + 0.5 * (prev[0] + nxt[0]) * w,
        cur[1] * (1 - w) + 0.5 * (prev[1] + nxt[1]) * w,
      ];
    }
    pts = next;
  }

  return { pts, cornerIndices };
}

function pushFloorClippedLine(out, a, alphaA, b, alphaB, yFloor) {
  if (yFloor === null) {
    out.push(a[0], a[1], a[2], alphaA, b[0], b[1], b[2], alphaB);
    return;
  }
  let ax = a[0], ay = a[1], az = a[2], aa = alphaA;
  let bx = b[0], by = b[1], bz = b[2], ba = alphaB;
  const aBelow = ay < yFloor;
  const bBelow = by < yFloor;
  if (aBelow && bBelow) return;
  if (aBelow) {
    const t = (yFloor - ay) / (by - ay);
    ax += (bx - ax) * t;
    ay = yFloor;
    az += (bz - az) * t;
    aa += (ba - aa) * t;
  } else if (bBelow) {
    const t = (yFloor - ay) / (by - ay);
    bx = ax + (bx - ax) * t;
    by = yFloor;
    bz = az + (bz - az) * t;
    ba = aa + (ba - aa) * t;
  }
  out.push(ax, ay, az, aa, bx, by, bz, ba);
}

/**
 * Build world-space curved frustum wireframe lines and volumetric cone mesh
 * from the actual valid perimeter of a camera's Brown-Conrady xyTable.
 * Works for any xyTable resolution (NFOV, WFOV, 16:9/4:3 color grids).
 *
 * @param {object} cam Entry from `calibration.cameras`, or `{ depthToWorld, ... }` / `{ gridToWorld, ... }`.
 * @param {{ width: number, height: number, xy: Float32Array, valid?: Uint8Array }} xyTable
 * @param {{ nearM?: number, midM?: number, farM?: number, floorY?: number, clipFloor?: boolean }} [opts]
 * @returns {{
 *   lineVertices: Float32Array,
 *   coneVertices: Float32Array,
 *   coneIndices: Uint32Array,
 * }}
 */
export function buildFrustumGeometry(
  cam,
  xyTable,
  { nearM = 0.50, midM = 2.18, farM = 3.10, floorY = 0, clipFloor = true } = {},
) {
  const empty = () => ({
    lineVertices: new Float32Array(0),
    coneVertices: new Float32Array(0),
    coneIndices: new Uint32Array(0),
  });
  if (
    !xyTable ||
    !(xyTable.width >= 2) ||
    !(xyTable.height >= 2) ||
    !xyTable.xy ||
    xyTable.xy.length < xyTable.width * xyTable.height * 4
  ) {
    return empty();
  }
  if (!Number.isFinite(nearM) || !Number.isFinite(farM) || farM <= 0.02 || nearM <= 0 || farM <= nearM) {
    return empty();
  }

  const rawPose = cam
    ? (cam.gridToWorld ?? cam.depthToWorld ?? cam.extrinsics ?? cam)
    : null;
  const { frame: dFrame } = parsePoseToFrame(rawPose, DEFAULT_D2W_R);
  const originW = [dFrame.t[0], dFrame.t[1], dFrame.t[2]];
  const yFloor = clipFloor ? (Number.isFinite(floorY) ? floorY : 0) + 0.002 : null;

  const { pts, cornerIndices } = extractValidPerimeter(xyTable, 96);
  const n = pts.length;
  if (n < 3) return empty();

  // Precompute world-space ray directions d_w = R_d2w * (x, y, 1) so p_w(z) = originW + z * d_w.
  const dirsW = pts.map(([x, y]) => applyFrameDir(dFrame, [x, y, 1]));
  const pointAt = (i, z) => {
    const d = dirsW[i];
    return [originW[0] + d[0] * z, originW[1] + d[1] * z, originW[2] + d[2] * z];
  };

  // 1. Wireframe lines: [x, y, z, alpha] stride 4, GL_LINES, clipped cleanly at y = 0.002.
  const lines = [];
  const addLoop = (z, alpha) => {
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      pushFloorClippedLine(lines, pointAt(i, z), alpha, pointAt(j, z), alpha, yFloor);
    }
  };

  addLoop(nearM, 0.85);
  if (midM > nearM + 1e-3 && midM < farM - 1e-3) {
    addLoop(midM, 0.24);
  }
  addLoop(farM, 0.42);

  // Crisp floor-intersection trace where each planar frustum quad meets yFloor.
  const zRange = Math.max(1e-3, farM - nearM);
  for (let i = 0; yFloor !== null && i < n; i++) {
    const j = (i + 1) % n;
    const q = [
      { p: pointAt(i, nearM), z: nearM },
      { p: pointAt(j, nearM), z: nearM },
      { p: pointAt(j, farM), z: farM },
      { p: pointAt(i, farM), z: farM },
    ];
    const hits = [];
    for (let e = 0; e < 4; e++) {
      const a = q[e];
      const b = q[(e + 1) % 4];
      const da = a.p[1] - yFloor;
      const db = b.p[1] - yFloor;
      if ((da < 0 && db >= 0) || (da >= 0 && db < 0)) {
        const t = da / (da - db);
        hits.push({
          x: a.p[0] + (b.p[0] - a.p[0]) * t,
          z: a.p[2] + (b.p[2] - a.p[2]) * t,
          depth: a.z + (b.z - a.z) * t,
        });
      }
    }
    if (hits.length === 2) {
      const h0 = hits[0];
      const h1 = hits[1];
      const a0 = 0.42 - 0.16 * clamp((h0.depth - nearM) / zRange, 0, 1);
      const a1 = 0.42 - 0.16 * clamp((h1.depth - nearM) / zRange, 0, 1);
      lines.push(h0.x, yFloor, h0.z, a0, h1.x, yFloor, h1.z, a1);
    }
  }

  // 8 radial corner/chamfer rays from D0 optical center (t_d2w) -> nearM -> farM.
  for (const ci of cornerIndices) {
    const pNear = pointAt(ci, nearM);
    const pFar = pointAt(ci, farM);
    pushFloorClippedLine(lines, originW, 0.22, pNear, 0.64, yFloor);
    pushFloorClippedLine(lines, pNear, 0.64, pFar, 0.28, yFloor);
  }

  // 2. Smooth lofted volumetric cone from z = 0.015 m (tAlong = 0) to z = farM (tAlong = 1).
  //    Vertex layout: [x, y, z, nx, ny, nz, tAlong, edgeFade] (stride 8).
  //    Compute outward normals in depth-camera space (OpenCV +X right, +Y down, +Z fwd):
  //    As i increases (theta 0 -> 2*PI), T_i x T_z points strictly outward.
  let cx = 0;
  let cy = 0;
  for (let i = 0; i < n; i++) {
    cx += pts[i][0];
    cy += pts[i][1];
  }
  cx /= n;
  cy /= n;

  const segNormalsCam = new Array(n);
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    const p0 = pts[i];
    const p1 = pts[j];
    const ti = [p1[0] - p0[0], p1[1] - p0[1], 0];
    const tz = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]), 1];
    let nc = v3Norm(v3Cross(ti, tz), [0, 1, 0]);
    const radialDot = nc[0] * (tz[0] - cx) + nc[1] * (tz[1] - cy);
    if (radialDot < 0) nc = v3Scale(nc, -1);
    segNormalsCam[i] = nc;
  }

  const vertNormalsW = new Array(n);
  const edgeFade = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const np = segNormalsCam[(i - 1 + n) % n];
    const nn = segNormalsCam[i];
    const avgCam = v3Norm(v3Add(np, nn), nn);
    vertNormalsW[i] = v3Norm(applyFrameDir(dFrame, avgCam), [0, 1, 0]);
    const turn = turningAngle(pts, i, 2);
    // 1.0 on faces, smoothly softened to ~0.55 around sharp chamfer corners.
    edgeFade[i] = 1.0 - 0.45 * smoothstep(0.14, 0.58, turn);
  }
  // Gently smooth edgeFade across immediate neighbors.
  const smoothFade = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    smoothFade[i] =
      0.25 * edgeFade[(i - 1 + n) % n] +
      0.50 * edgeFade[i] +
      0.25 * edgeFade[(i + 1) % n];
  }

  const zStart = Math.min(0.015, nearM * 0.25);
  const zRings = [
    zStart,
    Math.min(Math.max(zStart + 0.01, nearM), farM),
    zStart + (farM - zStart) * 0.5,
    farM,
  ].sort((a, b) => a - b);
  const uniqueZ = [];
  for (const z of zRings) {
    if (uniqueZ.length === 0 || z - uniqueZ[uniqueZ.length - 1] > 1e-3) uniqueZ.push(z);
  }
  const nRings = uniqueZ.length;
  const zSpan = Math.max(1e-4, farM - zStart);

  const coneVertices = new Float32Array(nRings * n * 8);
  let vo = 0;
  for (let r = 0; r < nRings; r++) {
    const z = uniqueZ[r];
    const tAlong = clamp((z - zStart) / zSpan, 0, 1);
    for (let i = 0; i < n; i++) {
      const p = pointAt(i, z);
      const nw = vertNormalsW[i];
      coneVertices[vo++] = p[0];
      coneVertices[vo++] = p[1];
      coneVertices[vo++] = p[2];
      coneVertices[vo++] = nw[0];
      coneVertices[vo++] = nw[1];
      coneVertices[vo++] = nw[2];
      coneVertices[vo++] = tAlong;
      coneVertices[vo++] = smoothFade[i];
    }
  }

  const coneIndices = new Uint32Array((nRings - 1) * n * 6);
  let io = 0;
  for (let r = 0; r < nRings - 1; r++) {
    const row0 = r * n;
    const row1 = (r + 1) * n;
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      const a = row0 + i;
      const b = row0 + j;
      const c = row1 + j;
      const d = row1 + i;
      coneIndices[io++] = a;
      coneIndices[io++] = b;
      coneIndices[io++] = c;
      coneIndices[io++] = a;
      coneIndices[io++] = c;
      coneIndices[io++] = d;
    }
  }

  return {
    lineVertices: new Float32Array(lines),
    coneVertices,
    coneIndices,
  };
}
