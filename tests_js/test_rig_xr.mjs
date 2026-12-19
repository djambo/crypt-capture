// Unit tests for rig_mesh.js, floor_detector.js, xr_align.js, xr.js, and overlays.js.
// Run with: node tests_js/test_rig_xr.mjs

import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  composeDepthToWorld,
  effectiveGravityView,
  gravityViewForRotation,
  m4FromQuatTranslation,
  m4FromRtRowMajor,
  m4FromYawXZ,
  m4Identity,
  m4InvertRigid,
  m4LookAt,
  m4Mul,
  m4Perspective,
  m4TransformDir,
  m4TransformPoint,
  m4Translate,
  normalizeRotationCw,
  parseRotationMode,
  quatFromUnitVectors,
  rollPoseForRotation,
  rotationFromGravityView,
  v3Dot,
  v3Norm,
} from '../web/js/engine/math3d.js';
import { getSensorStyle } from '../web/js/engine/palette.js';
import {
  computeFloorSnapTransform,
  detectFloorPlane,
  detectFloorPlaneAtSeed,
} from '../web/js/engine/floor_detector.js';
import {
  XRAlignSession,
  clearXrOffset,
  computeSkeletonHeadWorldXZ,
  loadXrOffset,
  saveXrOffset,
  solveYawXZ,
  solveYawXZRobust,
  validateXrOffset,
  wrapAngleRad,
} from '../web/js/engine/xr_align.js';
import {
  RIG_STRIDE_FLOATS,
  buildFrustumGeometry,
  buildSceneRigMeshes,
  buildSensorRigMesh,
  buildStageMeshes,
  buildSyncCables,
} from '../web/js/engine/rig_mesh.js';
import { XRController, XR_GRAB_SMOOTH } from '../web/js/engine/xr.js';
import {
  CALIB_BALL_STALE_MS,
  COCO17_BONES,
  FUSED_ACTIVE_MS,
  Overlays,
  REMOTE_XR_TIMEOUT_MS,
} from '../web/js/engine/overlays.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..');

let passed = 0;
async function test(name, fn) {
  await fn();
  passed++;
  console.log(`ok: ${name}`);
}

function makeRng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randGauss(rng) {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function assertClose(actual, expected, tol, msg = '') {
  assert.ok(
    Number.isFinite(actual) && Math.abs(actual - expected) <= tol,
    `${msg} expected ${expected} +/- ${tol}, got ${actual}`,
  );
}

function assertAllFinite(arr, label) {
  for (let i = 0; i < arr.length; i++) {
    if (!Number.isFinite(arr[i])) {
      assert.fail(`${label}[${i}] is not finite: ${arr[i]}`);
    }
  }
}

function assertValidPbrMesh(mesh, label, { allowEmpty = false } = {}) {
  assert.ok(mesh, `${label}: mesh missing`);
  assert.equal(mesh.strideFloats, RIG_STRIDE_FLOATS, `${label}: strideFloats`);
  assert.ok(mesh.vertices instanceof Float32Array, `${label}: vertices Float32Array`);
  assert.ok(mesh.indices instanceof Uint32Array, `${label}: indices Uint32Array`);
  assert.equal(mesh.vertices.length % 12, 0, `${label}: vertex length multiple of 12`);
  assert.equal(mesh.indices.length % 3, 0, `${label}: index length multiple of 3`);
  if (!allowEmpty) {
    assert.ok(mesh.vertices.length > 0 && mesh.indices.length > 0, `${label}: non-empty`);
  }
  assertAllFinite(mesh.vertices, `${label}.vertices`);
  const vCount = mesh.vertices.length / 12;
  for (let i = 0; i < mesh.indices.length; i++) {
    assert.ok(mesh.indices[i] < vCount, `${label}.indices[${i}] out of bounds`);
  }
}

function makeMockStorage() {
  const map = new Map();
  return {
    map,
    getItem: (k) => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => { map.set(k, String(v)); },
    removeItem: (k) => { map.delete(k); },
  };
}

function makeSyntheticXyTable(width, height, fovXDeg, fovYDeg, { chamfer = false, circular = false } = {}) {
  const xy = new Float32Array(width * height * 4);
  const cx = (width - 1) * 0.5;
  const cy = (height - 1) * 0.5;
  const fx = cx / Math.tan((fovXDeg * Math.PI) / 360);
  const fy = cy / Math.tan((fovYDeg * Math.PI) / 360);
  for (let v = 0; v < height; v++) {
    for (let u = 0; u < width; u++) {
      const nx = (u - cx) / cx;
      const ny = (v - cy) / cy;
      let valid = 1;
      if (circular && nx * nx + ny * ny > 0.96) valid = 0;
      if (chamfer && Math.abs(nx) + Math.abs(ny) > 1.55) valid = 0;
      const o = (v * width + u) * 4;
      if (valid) {
        const rx = (u - cx) / fx;
        const ry = (v - cy) / fy;
        // Mild barrel-like radial curve to exercise curved frustum perimeter.
        const r2 = rx * rx + ry * ry;
        const k = 1 + 0.04 * Math.min(r2, 2.0);
        xy[o] = rx * k;
        xy[o + 1] = ry * k;
        xy[o + 2] = 1;
        xy[o + 3] = 0;
      } else {
        xy[o] = NaN;
        xy[o + 1] = NaN;
        xy[o + 2] = 0;
        xy[o + 3] = 0;
      }
    }
  }
  return { width, height, xy };
}

function makeInwardDepthToWorld(azRad, radius, height, pitchDownRad = 0.2) {
  const eye = [Math.sin(azRad) * radius, height, Math.cos(azRad) * radius];
  const target = [0, height - Math.tan(pitchDownRad) * radius, 0];
  // m4LookAt gives world -> view (+X right, +Y up, -Z forward).
  const viewFromWorld = m4LookAt(eye, target, [0, 1, 0]);
  const worldFromView = m4InvertRigid(viewFromWorld);
  const rig = {
    R: [
      worldFromView[0], worldFromView[4], worldFromView[8],
      worldFromView[1], worldFromView[5], worldFromView[9],
      worldFromView[2], worldFromView[6], worldFromView[10],
    ],
    t: [worldFromView[12], worldFromView[13], worldFromView[14]],
  };
  return composeDepthToWorld(rig, null);
}

// ============================================================================
// 1. floor_detector.js
// ============================================================================

await test('floor_detector: tilted noisy floor + walls + subject + denser ceiling snaps < 2 mm', () => {
  const rng = makeRng(12345);
  // True floor in capture space: tilted ~14 deg and offset down to y = -0.85 m.
  const trueNormal = v3Norm([0.16, 0.97, -0.18]);
  const truePoint = [0.2, -0.85, -0.1];
  const qTilt = quatFromUnitVectors([0, 1, 0], trueNormal);
  const tiltMat = m4FromQuatTranslation(qTilt, truePoint);

  const pts = [];
  const push = (p) => pts.push(p[0], p[1], p[2]);

  // 1200 floor points with 4 mm Gaussian noise across 3.6 x 3.6 m.
  for (let i = 0; i < 1200; i++) {
    const lx = (rng() - 0.5) * 3.6;
    const lz = (rng() - 0.5) * 3.6;
    const ly = randGauss(rng) * 0.004;
    push(m4TransformPoint(tiltMat, [lx, ly, lz]));
  }
  // 1800 denser ceiling points at +2.6 m (must NOT beat the floor!).
  for (let i = 0; i < 1800; i++) {
    const lx = (rng() - 0.5) * 4.0;
    const lz = (rng() - 0.5) * 4.0;
    push(m4TransformPoint(tiltMat, [lx, 2.6 + randGauss(rng) * 0.003, lz]));
  }
  // 600 wall points (starting slightly above floor and up to 2.5 m).
  for (let i = 0; i < 600; i++) {
    const lx = (rng() - 0.5) * 4.0;
    const ly = 0.05 + rng() * 2.4;
    push(m4TransformPoint(tiltMat, [lx, ly, -1.9 + randGauss(rng) * 0.005]));
  }
  // 400 standing subject points.
  for (let i = 0; i < 400; i++) {
    const a = rng() * Math.PI * 2;
    const r = 0.12 + rng() * 0.12;
    const ly = 0.05 + rng() * 1.75;
    push(m4TransformPoint(tiltMat, [Math.cos(a) * r, ly, Math.sin(a) * r]));
  }
  // 5 stray outliers well below the floor + a couple of NaN/Inf points.
  for (let i = 0; i < 5; i++) {
    push(m4TransformPoint(tiltMat, [rng() - 0.5, -0.7 - rng() * 0.2, rng() - 0.5]));
  }
  push([NaN, 0, 0]);
  push([0, Infinity, 1]);

  const buf = new Float32Array(pts);
  const count = buf.length / 3;

  const plane = detectFloorPlane(buf, count, [0, 1, 0]);
  assert.ok(plane, 'expected floor plane to be detected');
  // Determinism check.
  const plane2 = detectFloorPlane(buf, count, [0, 1, 0]);
  assert.deepEqual(plane, plane2, 'detectFloorPlane must be deterministic');

  const dot = v3Dot(plane.normal, trueNormal);
  const angleDeg = (Math.acos(Math.min(1, Math.max(-1, dot))) * 180) / Math.PI;
  assert.ok(angleDeg < 0.2, `normal error too large: ${angleDeg.toFixed(4)} deg`);
  assert.ok(plane.inliers > 0 && plane.inliers <= plane.total);
  assert.ok(plane.rms > 0 && plane.rms < 0.01, `unexpected rms: ${plane.rms}`);
  assertClose(v3Dot(plane.normal, plane.point) + plane.d, 0, 1e-12, 'plane eq');

  const snapMat = computeFloorSnapTransform(plane, null, 0);
  // Check exact noiseless ground-truth floor corners + center snap within < 2 mm of y = 0.
  for (const [lx, lz] of [[0, 0], [-1.5, -1.5], [1.5, -1.5], [1.5, 1.5], [-1.5, 1.5]]) {
    const pOrig = m4TransformPoint(tiltMat, [lx, 0, lz]);
    const pSnap = m4TransformPoint(snapMat, pOrig);
    assert.ok(Math.abs(pSnap[1]) < 0.002, `snapped y=${pSnap[1]} m at (${lx},${lz}) exceeds 2 mm`);
  }
  // Composing with an existing currentCaptureMat (plane given in world space).
  const curMat = m4FromYawXZ(0.4, 0.5, -0.3, 0.25);
  const worldPlane = {
    normal: v3Norm(m4TransformDir(curMat, trueNormal)),
    point: m4TransformPoint(curMat, truePoint),
  };
  const composed = computeFloorSnapTransform(worldPlane, curMat, 0);
  const snappedOrigin = m4TransformPoint(composed, truePoint);
  assertClose(snappedOrigin[1], 0, 1e-6, 'composed snap y');
  const snappedN = m4TransformDir(composed, trueNormal);
  assertClose(snappedN[1], 1, 1e-6, 'composed snap normal y');

  // Too few points -> null; upside-down IMU upHint flips normal cleanly.
  assert.equal(detectFloorPlane(new Float32Array(30), 10), null);
  const flipped = computeFloorSnapTransform({ normal: [0, -1, 0], point: [0, 1.2, 0] }, null, 0);
  assertClose(m4TransformDir(flipped, [0, -1, 0])[1], 1, 1e-6, '180 deg flip');
  assertClose(m4TransformPoint(flipped, [0, 1.2, 0])[1], 0, 1e-6, '180 deg flip y');
});

// ============================================================================
// 2. xr_align.js
// ============================================================================

await test('xr_align: solveYawXZ exact recovery across all 4 quadrants matching m4FromYawXZ', () => {
  const src = [
    { x: -0.8, z: -0.4 },
    { x: 0.9, z: -0.2 },
    { x: 0.3, z: 1.1 },
    { x: -0.5, z: 0.7 },
  ];
  const cases = [
    { yaw: 0.0, x: 0.0, z: 0.0 },
    { yaw: 0.63, x: 1.25, z: -0.8 },     // Q1
    { yaw: 2.31, x: -2.4, z: 1.7 },      // Q2
    { yaw: -2.45, x: 3.1, z: 2.2 },      // Q3
    { yaw: -0.78, x: -1.1, z: -3.5 },    // Q4
    { yaw: Math.PI, x: 0.5, z: -0.5 },   // boundary
  ];
  for (const tc of cases) {
    const M = m4FromYawXZ(tc.yaw, tc.x, tc.z, 0);
    const dst = src.map((p) => {
      const w = m4TransformPoint(M, [p.x, 1.6, p.z]);
      return { x: w[0], z: w[2] };
    });
    const r = solveYawXZ(src, dst);
    assert.equal(r.ok, true, `solve failed for yaw=${tc.yaw}: ${r.reason}`);
    assertClose(wrapAngleRad(r.yaw - tc.yaw), 0, 1e-5, `yaw=${tc.yaw}`);
    assertClose(r.x, tc.x, 1e-5, `x for yaw=${tc.yaw}`);
    assertClose(r.z, tc.z, 1e-5, `z for yaw=${tc.yaw}`);
    assertClose(r.rmsMeters, 0, 1e-5, `rms for yaw=${tc.yaw}`);
  }
  // Rejects insufficient points & tiny spread without em-dashes.
  const tooFew = solveYawXZ(src.slice(0, 2), src.slice(0, 2));
  assert.equal(tooFew.ok, false);
  assert.ok(!tooFew.reason.includes('\u2014'));
  const tiny = [{ x: 0, z: 0 }, { x: 0.05, z: 0 }, { x: 0, z: 0.05 }];
  assert.equal(solveYawXZ(tiny, tiny).ok, false);
});

await test('xr_align: solveYawXZRobust rejects huge outlier (4-spot and 6-spot)', () => {
  const trueYaw = -1.92;
  const trueX = 1.4;
  const trueZ = -2.1;
  const M = m4FromYawXZ(trueYaw, trueX, trueZ, 0);
  const src6 = [
    { x: -1.0, z: -0.8 },
    { x: 1.0, z: -0.8 },
    { x: 1.1, z: 0.9 },
    { x: -0.9, z: 1.0 },
    { x: 0.1, z: 0.0 },
    { x: 0.4, z: -1.2 },
  ];
  const dst6 = src6.map((p) => {
    const w = m4TransformPoint(M, [p.x, 0, p.z]);
    return { x: w[0], z: w[2] };
  });
  // Inject a massive 120 m outlier on spot 2.
  dst6[2] = { x: dst6[2].x + 120, z: dst6[2].z - 85 };

  const r6 = solveYawXZRobust(src6, dst6);
  assert.equal(r6.ok, true);
  assert.equal(r6.dropped, 1);
  assert.equal(r6.pairs, 5);
  assertClose(wrapAngleRad(r6.yaw - trueYaw), 0, 1e-5, 'robust 6 yaw');
  assertClose(r6.x, trueX, 1e-5, 'robust 6 x');
  assertClose(r6.z, trueZ, 1e-5, 'robust 6 z');

  // 4-spot with 1 huge outlier.
  const r4 = solveYawXZRobust(src6.slice(0, 4), dst6.slice(0, 4));
  assert.equal(r4.ok, true);
  assert.equal(r4.dropped, 1);
  assertClose(wrapAngleRad(r4.yaw - trueYaw), 0, 1e-5, 'robust 4 yaw');
  assertClose(r4.x, trueX, 1e-5, 'robust 4 x');
  assertClose(r4.z, trueZ, 1e-5, 'robust 4 z');
});

await test('xr_align: validateXrOffset and load/save/clear with corrupt/absurd storage', () => {
  assert.equal(validateXrOffset({ x: 0, z: 0, yaw: 0 }), true);
  assert.equal(validateXrOffset({ x: 15, y: -5, z: -15, yaw: 3.14 }), true);
  assert.equal(validateXrOffset({ x: 15.01, z: 0, yaw: 0 }), false);
  assert.equal(validateXrOffset({ x: 0, z: -15.01, yaw: 0 }), false);
  assert.equal(validateXrOffset({ x: 0, y: 5.1, z: 0, yaw: 0 }), false);
  assert.equal(validateXrOffset({ x: NaN, z: 0, yaw: 0 }), false);
  assert.equal(validateXrOffset({ x: 0, z: Infinity, yaw: 0 }), false);
  assert.equal(validateXrOffset({ x: 0, z: 0, yaw: -Infinity }), false);
  assert.equal(validateXrOffset({ x: '1', z: 0, yaw: 0 }), false);
  assert.equal(validateXrOffset(null), false);
  assert.equal(validateXrOffset([]), false);

  const storage = makeMockStorage();
  assert.equal(saveXrOffset('relay.local:8765', { x: 1.2, y: 0.1, z: -0.5, yaw: 0.7 }, storage), true);
  assert.equal(saveXrOffset('relay.local:8765', { x: 99, z: 0, yaw: 0 }, storage), false);
  const loaded = loadXrOffset('relay.local:8765', storage);
  assertClose(loaded.x, 1.2, 1e-9);
  assertClose(loaded.y, 0.1, 1e-9);
  assertClose(loaded.z, -0.5, 1e-9);
  assertClose(loaded.yaw, 0.7, 1e-9);
  // Different hostKey stays isolated.
  assert.deepEqual(loadXrOffset('other:8765', storage), { x: 0, y: 0, z: 0, yaw: 0 });

  // Corrupt JSON -> reset & cleared.
  storage.setItem('crypt_xr_space:bad', '{not json');
  assert.deepEqual(loadXrOffset('bad', storage), { x: 0, y: 0, z: 0, yaw: 0 });
  assert.equal(storage.getItem('crypt_xr_space:bad'), null);

  // Absurd saved offset -> reset & cleared.
  storage.setItem('crypt_xr_space:far', JSON.stringify({ x: 42, y: 0, z: 0, yaw: 0 }));
  assert.deepEqual(loadXrOffset('far', storage), { x: 0, y: 0, z: 0, yaw: 0 });
  assert.equal(storage.getItem('crypt_xr_space:far'), null);

  // Legacy yawDeg record loads cleanly.
  storage.setItem('crypt_xr_space:legacy', JSON.stringify({ x: 0.5, z: -0.5, yawDeg: 90 }));
  assertClose(loadXrOffset('legacy', storage).yaw, Math.PI / 2, 1e-9);

  clearXrOffset('relay.local:8765', storage);
  assert.equal(storage.getItem('crypt_xr_space:relay.local:8765'), null);
});

await test('xr_align: computeSkeletonHeadWorldXZ and XRAlignSession state machine', () => {
  const raw = new Map();
  raw.set(0, { t: 1000, joints: { '0': [1.0, 1.6, 0.0, 0.8] } });
  raw.set(1, { t: 900, joints: { '0': [9, 9, 9, 0.2], '2': [1.2, 1.6, 0.2, 0.8] } }); // fallback to eye 2
  raw.set(2, { t: 400, joints: { '0': [50, 1.6, 50, 0.99] } }); // stale (>400 ms)
  raw.set('fused', { t: 1000, joints: { '0': [99, 1.6, 99, 1.0] } }); // ignored
  const capMat = m4Translate(0.5, 0, -0.5);
  const head = computeSkeletonHeadWorldXZ(raw, capMat, 1050);
  assert.ok(head);
  assert.equal(head.cameras, 2);
  assertClose(head.x, 1.6, 1e-6);
  assertClose(head.z, -0.4, 1e-6);

  const trueYaw = 1.1;
  const trueX = -0.8;
  const trueZ = 1.3;
  const M = m4FromYawXZ(trueYaw, trueX, trueZ, 0);
  const spots = [
    [-0.9, 1.6, -0.7],
    [0.9, 1.6, -0.7],
    [1.0, 1.6, 0.8],
    [-0.8, 1.6, 0.9],
    [0.0, 1.6, 0.1],
    [0.2, 1.6, -1.2],
  ];

  const sess = new XRAlignSession();
  sess.start();
  let t = 0;

  // Moving / too-short window -> reject commit.
  sess.tick({ xrRef: spots[0], bodyWorld: m4TransformPoint(M, spots[0]) }, (t += 100));
  assert.equal(sess.highlight, 'idle');
  const rej1 = sess.commit(t);
  assert.equal(rej1.accepted, false);
  assert.equal(rej1.reason, 'not-still');
  assert.equal(sess.highlight, 'reject');
  assert.ok(!rej1.status.includes('\u2014'));

  // Hold still for 600 ms at spot 0 with a steady skeleton head -> 'ready' and source 'skeleton'.
  for (let i = 0; i < 6; i++) {
    t += 100;
    const bw = m4TransformPoint(M, spots[0]);
    const st = sess.tick({
      xrRef: spots[0],
      xrWorld: spots[0],
      bodyWorld: [bw[0] + 0.12, bw[1], bw[2]], // biased centroid; steady head should win
      headWorld: { x: bw[0] + (i % 2 ? 0.005 : -0.005), z: bw[2] },
    }, t);
    if (i === 0) assert.equal(st.highlight, 'reject'); // still within 400 ms reject flash
  }
  assert.equal(sess.highlight, 'ready');
  const c0 = sess.commit(t);
  assert.equal(c0.accepted, true);
  assert.equal(c0.source, 'skeleton');
  assert.equal(c0.done, false);

  // Revisit within 0.2 m of spot 0 -> 'revisit' highlight and rejected commit.
  const near0 = [spots[0][0] + 0.2, 1.6, spots[0][2]];
  for (let i = 0; i < 6; i++) {
    t += 100;
    sess.tick({ xrRef: near0, bodyWorld: m4TransformPoint(M, near0) }, t);
  }
  assert.equal(sess.highlight, 'revisit');
  const rej2 = sess.commit(t);
  assert.equal(rej2.accepted, false);
  assert.equal(rej2.reason, 'revisit');
  assert.equal(sess.highlight, 'reject');

  // Spot 1 with jittery skeleton head (std > 0.06 m) -> falls back to centroid!
  t += 1000;
  for (let i = 0; i < 6; i++) {
    t += 100;
    const bw = m4TransformPoint(M, spots[1]);
    sess.tick({
      xrRef: spots[1],
      bodyWorld: bw,
      headWorld: { x: bw[0] + (i % 2 ? 0.15 : -0.15), z: bw[2] },
    }, t);
  }
  assert.equal(sess.highlight, 'ready');
  const c1 = sess.commit(t);
  assert.equal(c1.accepted, true);
  assert.equal(c1.source, 'centroid');

  // Spots 2..5 -> auto-solve at 6!
  let last = null;
  for (let s = 2; s < 6; s++) {
    t += 1000;
    const bw = m4TransformPoint(M, spots[s]);
    for (let i = 0; i < 6; i++) {
      t += 100;
      sess.tick({ xrRef: spots[s], bodyWorld: bw }, t);
    }
    last = sess.commit(t);
    assert.equal(last.accepted, true);
    assert.ok(!last.status.includes('\u2014'));
  }
  assert.equal(last.done, true);
  assert.equal(last.result.ok, true);
  assert.equal(sess.active, false);
  assert.equal(sess.breadcrumbs.length, 6);
  assert.equal(sess.breadcrumbs[0].source, 'skeleton');
  assert.equal(sess.breadcrumbs[1].source, 'centroid');
  assertClose(wrapAngleRad(last.result.yaw - trueYaw), 0, 1e-2, 'session yaw');
  assertClose(last.result.x, trueX, 1e-2, 'session x');
  assertClose(last.result.z, trueZ, 1e-2, 'session z');
});

// ============================================================================
// 3. rig_mesh.js
// ============================================================================

await test('rig_mesh: buildSceneRigMeshes on real calibration.json + 0 sensors + buildStageMeshes', () => {
  const calPath = path.join(REPO_ROOT, 'web/data/calibration.json');
  const cal = JSON.parse(fs.readFileSync(calPath, 'utf8'));
  const rig = buildSceneRigMeshes(cal);
  assert.equal(rig.cameras.length, cal.cameras.length);
  for (let i = 0; i < rig.cameras.length; i++) {
    const c = rig.cameras[i];
    assert.equal(c.hasTripod, true);
    assertValidPbrMesh(c.housing, `cal.cam[${i}].housing`);
    assertValidPbrMesh(c.tripod, `cal.cam[${i}].tripod`);
    assertValidPbrMesh(c.emissiveLens, `cal.cam[${i}].emissiveLens`);
    assertAllFinite(c.lensOriginWorld, `cal.cam[${i}].lensOriginWorld`);
    assertAllFinite(c.labelAnchorWorld, `cal.cam[${i}].labelAnchorWorld`);
    // Verify tripod rests flush on y = 0 (min y == 0 within float32 eps).
    let minY = Infinity;
    for (let k = 1; k < c.tripod.vertices.length; k += 12) {
      if (c.tripod.vertices[k] < minY) minY = c.tripod.vertices[k];
    }
    assertClose(minY, 0, 1e-5, `cal.cam[${i}] tripod minY`);
  }
  assertValidPbrMesh(rig.cables, 'cal.cables');

  // Verify derived housing frame matches calibration.json housing_to_world_R.
  const k0 = cal.cameras[0];
  const derived = buildSensorRigMesh({
    sensorId: 0,
    slotIndex: 0,
    calibrated: true,
    depthToWorld: { R: k0.extrinsics.depth_to_world_R, t: k0.extrinsics.depth_to_world_t_m },
    internalDepthTiltDeg: k0.internal_depth_tilt_deg,
  });
  for (let i = 0; i < 9; i++) {
    assertClose(derived.meta.housingToWorld.R[i], k0.extrinsics.housing_to_world_R[i], 1e-12, `hR[${i}]`);
  }

  // 0 sensors handled gracefully.
  const emptyRig = buildSceneRigMeshes({ cameras: [] });
  assert.equal(emptyRig.cameras.length, 0);
  assertValidPbrMesh(emptyRig.cables, 'empty.cables', { allowEmpty: true });
  assert.equal(emptyRig.cables.indices.length, 0);
  assert.deepEqual(buildStageMeshes(), []);
});

await test('rig_mesh: buildSensorRigMesh for 1, 4, 6 sensors, edge poses, and buildSyncCables', () => {
  for (const count of [1, 4, 6]) {
    const entries = [];
    for (let i = 0; i < count; i++) {
      const az = (i / count) * Math.PI * 2;
      const d2w = makeInwardDepthToWorld(az, 2.2, 1.24, 0.15);
      const entry = buildSensorRigMesh({
        sensorId: i,
        slotIndex: i,
        label: `K${i}`,
        calibrated: true,
        depthToWorld: d2w,
      });
      assert.equal(entry.hasTripod, true, `n=${count} i=${i} hasTripod`);
      assertValidPbrMesh(entry.housing, `n=${count} i=${i} housing`);
      assertValidPbrMesh(entry.tripod, `n=${count} i=${i} tripod`);
      assertValidPbrMesh(entry.emissiveLens, `n=${count} i=${i} emissiveLens`);
      assert.equal(entry.meta.colorHex, getSensorStyle(i).hex);
      entries.push(entry);
    }
    const cables = buildSyncCables(entries);
    if (count < 2) {
      assert.equal(cables, null, 'single sensor should produce null sync cables');
    } else {
      assertValidPbrMesh(cables, `n=${count} syncCables`);
    }
  }

  // Also test buildSceneRigMeshes with 6 cameras (no 3-cam cap) and missing color_rgb.
  const cal6 = {
    cameras: Array.from({ length: 6 }, (_, i) => {
      const m = makeInwardDepthToWorld((i / 6) * Math.PI * 2, 3.2, 1.5, 0.2);
      return {
        id: `K${i}`,
        extrinsics: {
          depth_to_world_R: [m[0], m[4], m[8], m[1], m[5], m[9], m[2], m[6], m[10]],
          depth_to_world_t_m: [m[12], m[13], m[14]],
        },
      };
    }),
  };
  const rig6 = buildSceneRigMeshes(cal6);
  assert.equal(rig6.cameras.length, 6);
  assertValidPbrMesh(rig6.cables, 'rig6.cables');

  // Uncalibrated at origin -> no tripod.
  const uncal = buildSensorRigMesh({
    sensorId: 0,
    calibrated: false,
    depthToWorld: composeDepthToWorld(null),
  });
  assert.equal(uncal.hasTripod, false);
  assert.equal(uncal.tripod, null);
  assertValidPbrMesh(uncal.housing, 'uncal.housing');

  // Low camera (0.20 m) -> no tripod; boundary 0.35 m -> clean tripod on floorY.
  const tooLow = buildSensorRigMesh({
    sensorId: 0,
    calibrated: true,
    depthToWorld: makeInwardDepthToWorld(0, 1.5, 0.20, 0.0),
  });
  assert.equal(tooLow.hasTripod, false);
  const lowOk = buildSensorRigMesh({
    sensorId: 0,
    calibrated: true,
    depthToWorld: makeInwardDepthToWorld(0, 1.5, 0.35, 0.0),
  });
  assert.equal(lowOk.hasTripod, true);
  assertValidPbrMesh(lowOk.tripod, 'lowOk.tripod');
  for (let k = 1; k < lowOk.tripod.vertices.length; k += 12) {
    assert.ok(lowOk.tripod.vertices[k] >= -1e-5, `lowOk tripod dips below floor: ${lowOk.tripod.vertices[k]}`);
  }

  // Tall camera (2.4 m) -> tripod; ceiling mount (3.0 m) -> no tripod.
  const tallOk = buildSensorRigMesh({
    sensorId: 0,
    calibrated: true,
    depthToWorld: makeInwardDepthToWorld(0, 2.0, 2.4, 0.25),
  });
  assert.equal(tallOk.hasTripod, true);
  assertValidPbrMesh(tallOk.tripod, 'tallOk.tripod');
  const ceiling = buildSensorRigMesh({
    sensorId: 0,
    calibrated: true,
    depthToWorld: makeInwardDepthToWorld(0, 2.0, 3.0, 0.3),
  });
  assert.equal(ceiling.hasTripod, false);
  assert.equal(ceiling.tripod, null);
  assertValidPbrMesh(ceiling.housing, 'ceiling.housing');

  // Inverted camera (depth +Y points world +Y => upDot = -1) -> no tripod.
  const inverted = buildSensorRigMesh({
    sensorId: 1,
    calibrated: true,
    depthToWorld: { R: [-1, 0, 0, 0, 1, 0, 0, 0, -1], t: [1.0, 1.24, 1.0] },
  });
  assert.equal(inverted.hasTripod, false);
  assert.equal(inverted.tripod, null);
  assertValidPbrMesh(inverted.housing, 'inverted.housing');

  // NaN / degenerate pose + NaN color_rgb -> no NaNs, no tripod.
  const bad = buildSensorRigMesh({
    sensorId: 2,
    calibrated: true,
    depthToWorld: { R: [NaN, 0, 0, 0, 0, 0, 0, 0, 0], t: [0, NaN, 0] },
    color_rgb: [NaN, 0.5, 1],
  });
  assert.equal(bad.hasTripod, false);
  assert.equal(bad.meta.poseValid, false);
  assertValidPbrMesh(bad.housing, 'bad.housing');
  assertValidPbrMesh(bad.emissiveLens, 'bad.emissiveLens');

  // Sync cables skip uncalibrated/ceiling/inverted entries and return null if <2 remain.
  assert.equal(buildSyncCables([uncal, ceiling, inverted, tallOk]), null);
  // Two calibrated sensors at same azimuth (direct floor run) + custom floorY.
  const sA = buildSensorRigMesh({ sensorId: 0, calibrated: true, depthToWorld: makeInwardDepthToWorld(0, 1.5, 1.5, 0.1) }, { floorY: 0.25 });
  const sB = buildSensorRigMesh({ sensorId: 1, calibrated: true, depthToWorld: makeInwardDepthToWorld(0, 2.5, 1.5, 0.1) }, { floorY: 0.25 });
  const colCables = buildSyncCables([sA, sB], { floorY: 0.25, includeUsb: true });
  assertValidPbrMesh(colCables, 'collinear.cables');
  // Raw sensorSpec input to buildSyncCables.
  const rawCables = buildSyncCables([
    { sensorId: 0, calibrated: true, depthToWorld: makeInwardDepthToWorld(0, 2.0, 1.24) },
    { sensorId: 1, calibrated: true, depthToWorld: makeInwardDepthToWorld(2.0, 2.0, 1.24) },
  ]);
  assertValidPbrMesh(rawCables, 'rawSpec.cables');
});

await test('rig_mesh: buildFrustumGeometry for NFOV 640x576, WFOV 1024x1024, 1280x720, and both cam shapes', () => {
  const cal = JSON.parse(fs.readFileSync(path.join(REPO_ROOT, 'web/data/calibration.json'), 'utf8'));
  const d2w = makeInwardDepthToWorld(0.4, 2.2, 1.24, 0.18);
  const cases = [
    { name: 'NFOV 640x576 (cal shape)', cam: cal.cameras[0], xy: makeSyntheticXyTable(640, 576, 75, 65, { chamfer: true }) },
    { name: 'NFOV 320x288', cam: { depthToWorld: d2w }, xy: makeSyntheticXyTable(320, 288, 75, 65, { chamfer: true }) },
    { name: 'WFOV 1024x1024 (circular)', cam: { depthToWorld: d2w }, xy: makeSyntheticXyTable(1024, 1024, 120, 120, { circular: true }) },
    { name: 'Color 1280x720 (16:9)', cam: { depthToWorld: d2w }, xy: makeSyntheticXyTable(1280, 720, 90, 59) },
    { name: 'Color 640x480 (4:3)', cam: { depthToWorld: d2w }, xy: makeSyntheticXyTable(640, 480, 80, 62) },
  ];
  for (const tc of cases) {
    const f = buildFrustumGeometry(tc.cam, tc.xy, { nearM: 0.5, midM: 2.18, farM: 3.1 });
    assert.ok(f.lineVertices.length > 0 && f.lineVertices.length % 4 === 0, `${tc.name} lines`);
    assert.ok(f.coneVertices.length > 0 && f.coneVertices.length % 8 === 0, `${tc.name} coneVerts`);
    assert.ok(f.coneIndices.length > 0 && f.coneIndices.length % 3 === 0, `${tc.name} coneIdx`);
    assertAllFinite(f.lineVertices, `${tc.name}.lineVertices`);
    assertAllFinite(f.coneVertices, `${tc.name}.coneVertices`);
    const vc = f.coneVertices.length / 8;
    for (let i = 0; i < f.coneIndices.length; i++) {
      assert.ok(f.coneIndices[i] < vc, `${tc.name}.coneIndices[${i}]`);
    }
  }
  // All-invalid xyTable returns empty arrays safely.
  const emptyF = buildFrustumGeometry({ depthToWorld: d2w }, { width: 16, height: 16, xy: new Float32Array(16 * 16 * 4) });
  assert.equal(emptyF.lineVertices.length, 0);
  assert.equal(emptyF.coneIndices.length, 0);
});

// ============================================================================
// 4. xr.js
// ============================================================================

function makeMockController(handedness) {
  const pulses = [];
  const buttons = Array.from({ length: 6 }, () => ({ pressed: false, value: 0 }));
  return {
    handedness,
    targetRaySpace: { id: `${handedness}-ray` },
    gripSpace: { id: `${handedness}-grip` },
    gamepad: {
      buttons,
      hapticActuators: [{
        pulse(intensity, ms) {
          pulses.push({ intensity, ms });
          return Promise.resolve(true);
        },
      }],
    },
    _pulses: pulses,
  };
}

class MockXRWebGLLayer {
  constructor(session, gl, opts) {
    this.session = session;
    this.gl = gl;
    this.opts = opts;
    this.fixedFoveation = 0;
    this.framebuffer = { __mockXrFbo: true };
  }
  getViewport(view) {
    return view.eye === 'left'
      ? { x: 0, y: 0, width: 1024, height: 1024 }
      : { x: 1024, y: 0, width: 1024, height: 1024 };
  }
}

class MockXRSession {
  constructor({ supportLocalFloor = true, bounds = null } = {}) {
    this.supportLocalFloor = supportLocalFloor;
    this.bounds = bounds;
    this.listeners = new Map();
    this.inputSources = [];
    this.renderState = null;
    this.ended = false;
    this._nextRaf = 1;
    this._rafs = new Map();
  }
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, new Set());
    this.listeners.get(type).add(fn);
  }
  removeEventListener(type, fn) {
    this.listeners.get(type)?.delete(fn);
  }
  dispatch(type, ev = {}) {
    for (const fn of [...(this.listeners.get(type) || [])]) fn(ev);
  }
  updateRenderState(state) {
    this.renderState = state;
  }
  async requestReferenceSpace(type) {
    if (type === 'local-floor') {
      if (!this.supportLocalFloor) throw new Error('no local-floor');
      return { type: 'local-floor' };
    }
    if (type === 'bounded-floor') {
      if (!this.bounds) throw new Error('no bounded-floor');
      return { type: 'bounded-floor', boundsGeometry: this.bounds, addEventListener() {}, removeEventListener() {} };
    }
    if (type === 'local') return { type: 'local' };
    throw new Error(`unknown ref space ${type}`);
  }
  requestAnimationFrame(cb) {
    const id = this._nextRaf++;
    this._rafs.set(id, cb);
    return id;
  }
  cancelAnimationFrame(id) {
    this._rafs.delete(id);
  }
  step(time, frame) {
    const entries = [...this._rafs.entries()];
    this._rafs.clear();
    for (const [, cb] of entries) cb(time, frame);
  }
  async end() {
    if (this.ended) return;
    this.ended = true;
    this.dispatch('end', {});
  }
}

function makeMockFrame(session, headMat, poseMap) {
  const proj = m4Perspective(Math.PI / 2, 1, 0.05, 50);
  const leftEye = m4Mul(headMat, m4Translate(-0.032, 0, 0));
  const rightEye = m4Mul(headMat, m4Translate(0.032, 0, 0));
  return {
    session,
    getViewerPose() {
      return {
        transform: { matrix: headMat },
        views: [
          { eye: 'left', transform: { matrix: leftEye }, projectionMatrix: proj },
          { eye: 'right', transform: { matrix: rightEye }, projectionMatrix: proj },
        ],
      };
    },
    getPose(space) {
      const m = poseMap.get(space);
      return m ? { transform: { matrix: m } } : null;
    },
  };
}

await test('xr: stereo views, bounded-floor, X1 triggers, X1.5 grab-refine guards, B-button flashlight, xr_pose, exit', async () => {
  const storage = makeMockStorage();
  const bounds = [{ x: -1.5, z: -1.2 }, { x: 1.5, z: -1.2 }, { x: 1.5, z: 1.2 }, { x: -1.5, z: 1.2 }];
  const session = new MockXRSession({ bounds });
  const left = makeMockController('left');
  const right = makeMockController('right');
  session.inputSources = [left, right];

  let makeCompatCalls = 0;
  let boundNullFbo = false;
  const mockGl = {
    FRAMEBUFFER: 0x8d40,
    async makeXRCompatible() { makeCompatCalls++; },
    bindFramebuffer(_t, fbo) { if (fbo === null) boundNullFbo = true; },
  };
  const mockNav = {
    xr: {
      async isSessionSupported(mode) { return mode === 'immersive-vr'; },
      async requestSession() { return session; },
    },
  };

  assert.equal(await XRController.isSupported(mockNav), true);
  assert.equal(await XRController.isSupported({}), false);

  const sessionEvents = [];
  const broadcasts = [];
  const flashEvents = [];
  const statuses = [];
  let centroid = [0, 1.0, 0];
  let bgActive = true;

  const xr = new XRController(mockGl, {
    navigator: mockNav,
    XRWebGLLayerCtor: MockXRWebGLLayer,
    storage,
    poseIntervalMs: 40,
    onSessionChange: (active, info) => sessionEvents.push({ active, info }),
    onStatus: (s) => statuses.push(s),
    onPoseBroadcast: (msg) => broadcasts.push(msg),
    onFlashlightChange: (st) => flashEvents.push(st),
    getSubjectCentroidWorld: () => centroid,
    isBgSubtracted: () => bgActive,
  });

  xr.setHostKey('test.local:8765');
  // Non-zero yaw + XZ: yaw = +pi/2 => x' = z + tx, z' = -x + tz.
  assert.equal(xr.setOffset({ x: 2.0, z: -1.0, yaw: Math.PI / 2 }, true), true);

  let lastViews = null;
  await xr.enter((_t, _f, views, layer) => {
    lastViews = views;
    assert.equal(layer.framebuffer.__mockXrFbo, true);
  });
  // Flush microtask for bounded-floor.
  await Promise.resolve();
  assert.equal(makeCompatCalls, 1);
  assert.equal(xr.isPresenting(), true);
  assert.equal(sessionEvents.length, 1);
  assert.equal(sessionEvents[0].active, true);
  assert.equal(xr.getGizmoState().bounds.length, 4);

  const poseMap = new Map();
  poseMap.set(left.targetRaySpace, m4Translate(-0.25, 1.1, -0.3));
  poseMap.set(right.targetRaySpace, m4Translate(0.25, 1.1, -0.3));
  const headRef = m4Translate(0, 1.6, 0);

  // Step frame 1 at t = 1000 ms -> verify stereo camPos & viewMat.
  session.step(1000, makeMockFrame(session, headRef, poseMap));
  assert.equal(lastViews.length, 2);
  // Left eye at ref (-0.032, 1.6, 0) rotated by +pi/2 + (2, 0, -1) => (2.0, 1.6, -1 + 0.032).
  assertClose(lastViews[0].camPos[0], 2.0, 1e-5, 'left camPos x');
  assertClose(lastViews[0].camPos[1], 1.6, 1e-5, 'left camPos y');
  assertClose(lastViews[0].camPos[2], -0.968, 1e-5, 'left camPos z');
  assertClose(lastViews[1].camPos[2], -1.032, 1e-5, 'right camPos z');
  // viewMat * camPos == (0, 0, 0).
  const eyeOrigin = m4TransformPoint(lastViews[0].viewMat, lastViews[0].camPos);
  assertClose(eyeOrigin[0], 0, 1e-5);
  assertClose(eyeOrigin[1], 0, 1e-5);
  assertClose(eyeOrigin[2], 0, 1e-5);
  assert.equal(xr.getRepellersWorld().length, 2);

  // xr_pose broadcast throttling (40 ms -> 25 Hz).
  assert.equal(broadcasts.length, 1);
  assert.equal(broadcasts[0].cmd, 'xr_pose');
  assert.equal(broadcasts[0].ctl.length, 2);
  assert.equal(broadcasts[0].rect.length, 4);
  session.step(1016, makeMockFrame(session, headRef, poseMap));
  assert.equal(broadcasts.length, 1, 'should throttle within 40 ms');
  session.step(1045, makeMockFrame(session, headRef, poseMap));
  assert.equal(broadcasts.length, 2, 'should emit after 40 ms');

  // B-button (buttons[5]) rising-edge flashlight toggle on right controller.
  assert.equal(xr.getFlashlightState().on, false);
  right.gamepad.buttons[5].pressed = true;
  session.step(1060, makeMockFrame(session, headRef, poseMap));
  const flOn = xr.getFlashlightState();
  assert.equal(flOn.on, true);
  // Local -Z rotated by +pi/2 around +Y: x' = -1, z' = 0.
  assertClose(flOn.dir[0], -1, 1e-5, 'flashlight dir x');
  assertClose(flOn.dir[2], 0, 1e-5, 'flashlight dir z');
  // Holding B down does NOT toggle again.
  session.step(1075, makeMockFrame(session, headRef, poseMap));
  assert.equal(xr.getFlashlightState().on, true);
  // Release and press again -> off.
  right.gamepad.buttons[5].pressed = false;
  session.step(1090, makeMockFrame(session, headRef, poseMap));
  right.gamepad.buttons[5].pressed = true;
  session.step(1105, makeMockFrame(session, headRef, poseMap));
  assert.equal(xr.getFlashlightState().on, false);
  right.gamepad.buttons[5].pressed = false;
  assert.equal(flashEvents.length, 2);

  // Trigger-driven X1 align: both triggers start, single trigger commits 3 spots, finish early.
  xr.resetOffset();
  const trueRig = m4FromYawXZ(-0.6, 1.1, -0.7, 0);
  const alignSpots = [
    [-0.8, 1.6, -0.5],
    [0.8, 1.6, -0.5],
    [0.0, 1.6, 0.9],
  ];
  let t = 2000;
  centroid = m4TransformPoint(trueRig, alignSpots[0]);
  session.dispatch('selectstart', { inputSource: left });
  assert.equal(xr.getAlignState().active, false);
  session.dispatch('selectstart', { inputSource: right });
  assert.equal(xr.getAlignState().active, true);
  session.dispatch('selectend', { inputSource: left });
  session.dispatch('selectend', { inputSource: right });

  // Reject pull before still -> short haptic (25 ms).
  const pulsesBefore = left._pulses.length;
  session.dispatch('selectstart', { inputSource: right });
  session.dispatch('selectend', { inputSource: right });
  assert.equal(left._pulses[pulsesBefore].ms, 25);

  // Capture 3 spots and finish via desktop startOrFinishAlign().
  for (let s = 0; s < 3; s++) {
    t += 1000;
    const sp = alignSpots[s];
    centroid = m4TransformPoint(trueRig, sp);
    for (let k = 0; k < 6; k++) {
      t += 100;
      session.step(t, makeMockFrame(session, m4Translate(sp[0], sp[1], sp[2]), poseMap));
    }
    session.dispatch('selectstart', { inputSource: right });
    session.dispatch('selectend', { inputSource: right });
  }
  assert.equal(xr.getAlignState().captures, 3);
  const fin = xr.startOrFinishAlign();
  assert.equal(fin.ok, true);
  assertClose(xr.getOffset().x, 1.1, 1e-4, 'X1 solved x');
  assertClose(xr.getOffset().z, -0.7, 1e-4, 'X1 solved z');
  assertClose(wrapAngleRad(xr.getOffset().yaw - (-0.6)), 0, 1e-4, 'X1 solved yaw');

  // X1.5 two-hand grip grab-refine + all 5 glitch guards.
  xr.setOffset({ x: 0, y: 0, z: 0, yaw: 0 }, true);
  poseMap.set(left.targetRaySpace, m4Translate(-0.3, 1.1, 0));
  poseMap.set(right.targetRaySpace, m4Translate(0.3, 1.1, 0));
  session.step((t += 16), makeMockFrame(session, headRef, poseMap));

  session.dispatch('squeezestart', { inputSource: left });
  session.dispatch('squeezestart', { inputSource: right });
  assert.equal(xr.getGizmoState().highlight, 'grab');

  // Smooth valid move: both hands move +0.10 m in +X => rig shifts -0.10 * XR_GRAB_SMOOTH.
  poseMap.set(left.targetRaySpace, m4Translate(-0.2, 1.1, 0));
  poseMap.set(right.targetRaySpace, m4Translate(0.4, 1.1, 0));
  session.step((t += 16), makeMockFrame(session, headRef, poseMap));
  const afterMove = xr.getOffset();
  assertClose(afterMove.x, -0.1 * XR_GRAB_SMOOTH, 1e-5, 'grab smooth x');
  // Not yet persisted mid-drag.
  assertClose(loadXrOffset('test.local:8765', storage).x, 0, 1e-9, 'not persisted mid-drag');

  // Guard 1: non-finite pose skipped.
  const nanMat = m4Translate(NaN, 1.1, 0);
  poseMap.set(left.targetRaySpace, nanMat);
  session.step((t += 16), makeMockFrame(session, headRef, poseMap));
  assertClose(xr.getOffset().x, afterMove.x, 1e-9, 'NaN pose skipped');

  // Guard 3: >0.3 m jump rejected + re-seeded (even if it stays at the jumped spot next frame!).
  poseMap.set(left.targetRaySpace, m4Translate(1.5, 1.1, 0));
  poseMap.set(right.targetRaySpace, m4Translate(2.1, 1.1, 0));
  session.step((t += 16), makeMockFrame(session, headRef, poseMap));
  assertClose(xr.getOffset().x, afterMove.x, 1e-9, 'jump >0.3m rejected');
  session.step((t += 16), makeMockFrame(session, headRef, poseMap));
  assertClose(xr.getOffset().x, afterMove.x, 1e-5, 're-seeded jump does not fling next frame');

  // Guard 2: hands < 0.12 m apart skipped (step each hand by 0.25 m <= 0.3 m toward 1.8).
  poseMap.set(left.targetRaySpace, m4Translate(1.75, 1.1, 0));
  poseMap.set(right.targetRaySpace, m4Translate(1.85, 1.1, 0)); // spread = 0.10 m < 0.12 m
  session.step((t += 16), makeMockFrame(session, headRef, poseMap));
  assertClose(xr.getOffset().x, afterMove.x, 1e-5, 'close hands skipped');

  // Release persists!
  session.dispatch('squeezeend', { inputSource: left });
  session.dispatch('squeezeend', { inputSource: right });
  assertClose(loadXrOffset('test.local:8765', storage).x, afterMove.x, 1e-5, 'persisted on release');

  // Guard 5: >15 m rejection keeps last good alignment.
  xr.setOffset({ x: 14.9, y: 0, z: 0, yaw: 0 }, true);
  poseMap.set(left.targetRaySpace, m4Translate(-0.3, 1.1, 0));
  poseMap.set(right.targetRaySpace, m4Translate(0.3, 1.1, 0));
  session.step((t += 16), makeMockFrame(session, headRef, poseMap));
  session.dispatch('squeezestart', { inputSource: left });
  session.dispatch('squeezestart', { inputSource: right });
  // Move hands -0.25 m (<= 0.3 m step) -> solved x = 15.15 > 15 m -> rejected!
  poseMap.set(left.targetRaySpace, m4Translate(-0.55, 1.1, 0));
  poseMap.set(right.targetRaySpace, m4Translate(0.05, 1.1, 0));
  session.step((t += 16), makeMockFrame(session, headRef, poseMap));
  assertClose(xr.getOffset().x, 14.9, 1e-9, '>15 m grab rejected');
  session.dispatch('squeezeend', { inputSource: left });
  session.dispatch('squeezeend', { inputSource: right });

  // Clean exit().
  await xr.exit();
  assert.equal(xr.isPresenting(), false);
  assert.equal(session.ended, true);
  assert.equal(session._rafs.size, 0);
  assert.equal(xr.getRepellersWorld().length, 0);
  assert.equal(xr.getGizmoState().head, null);
  assert.equal(boundNullFbo, false);
  assert.equal(sessionEvents[sessionEvents.length - 1].active, false);
  for (const s of statuses) assert.ok(!s.includes('\u2014'), `em-dash in status: ${s}`);

  // 'local' fallback adds assumed 1.6 m eye height.
  const localSess = new MockXRSession({ supportLocalFloor: false });
  const localXr = new XRController(mockGl, {
    navigator: { xr: { async requestSession() { return localSess; } } },
    XRWebGLLayerCtor: MockXRWebGLLayer,
    storage: makeMockStorage(),
  });
  let localViews = null;
  await localXr.enter((_t, _f, views) => { localViews = views; });
  localSess.step(10, makeMockFrame(localSess, m4Identity(), new Map()));
  assert.equal(localXr.getReferenceSpaceType(), 'local');
  assertClose(localViews[0].camPos[1], 1.6, 1e-5, 'local fallback eye height');
  await localXr.exit();
});

// ============================================================================
// 5. overlays.js (mock WebGL2 contract, state restore, expiry, GLSL sanity)
// ============================================================================

function makeMockWebGL2() {
  const state = {
    enabled: new Set([0x0b71]), // DEPTH_TEST on initially
    blendSrcRgb: 1, blendDstRgb: 0, blendSrcA: 1, blendDstA: 0,
    depthFunc: 0x0201, depthMask: true, cullFace: 0x0405, frontFace: 0x0901,
    draws: [],
    uploads: [],
    shaders: [],
    deleted: { vao: 0, buf: 0, prog: 0 },
    uniforms: {},
    getParamCalls: 0,
    isEnabledCalls: 0,
  };
  const gl = {
    VERTEX_SHADER: 0x8b31, FRAGMENT_SHADER: 0x8b30,
    COMPILE_STATUS: 0x8b81, LINK_STATUS: 0x8b82, ACTIVE_UNIFORMS: 0x8b86,
    ARRAY_BUFFER: 0x8892, ELEMENT_ARRAY_BUFFER: 0x8893,
    STATIC_DRAW: 0x88e4, DYNAMIC_DRAW: 0x88e8,
    FLOAT: 0x1406, UNSIGNED_SHORT: 0x1403,
    TRIANGLES: 0x0004, LINES: 0x0001, POINTS: 0x0000,
    BLEND: 0x0be2, DEPTH_TEST: 0x0b71, CULL_FACE: 0x0b44,
    BACK: 0x0405, CCW: 0x0901, LEQUAL: 0x0203,
    SRC_ALPHA: 0x0302, ONE_MINUS_SRC_ALPHA: 0x0303,
    BLEND_SRC_RGB: 0x80c9, BLEND_DST_RGB: 0x80c8,
    BLEND_SRC_ALPHA: 0x80cb, BLEND_DST_ALPHA: 0x80ca,
    DEPTH_FUNC: 0x0b74, DEPTH_WRITEMASK: 0x0b72,
    CULL_FACE_MODE: 0x0b45, FRONT_FACE: 0x0b46,
    ALIASED_POINT_SIZE_RANGE: 0x846d,
    isContextLost: () => false,
    createShader: (type) => ({ type, src: '' }),
    shaderSource: (sh, src) => { sh.src = src; state.shaders.push(src); },
    compileShader: () => {},
    getShaderParameter: () => true,
    getShaderInfoLog: () => '',
    deleteShader: () => {},
    createProgram: () => ({}),
    attachShader: () => {},
    linkProgram: () => {},
    getProgramParameter: (_p, pname) => (pname === 0x8b86 ? 4 : true),
    getActiveUniform: (_p, i) => ({ name: ['uViewProj', 'uCamPos', 'uDirectOutput', 'uDirectExposure'][i] }),
    getUniformLocation: (_p, name) => name,
    deleteProgram: () => { state.deleted.prog++; },
    createBuffer: () => ({}),
    deleteBuffer: () => { state.deleted.buf++; },
    bindBuffer: () => {},
    bufferData: () => {},
    bufferSubData: (_t, _o, arr) => {
      assertAllFinite(arr, 'overlay upload');
      state.uploads.push(arr.length);
    },
    createVertexArray: () => ({}),
    deleteVertexArray: () => { state.deleted.vao++; },
    bindVertexArray: () => {},
    enableVertexAttribArray: () => {},
    vertexAttribPointer: () => {},
    vertexAttribDivisor: () => {},
    useProgram: () => {},
    uniformMatrix4fv: () => {},
    uniform3f: () => {},
    uniform1f: (loc, v) => { state.uniforms[loc] = v; },
    isEnabled: (cap) => { state.isEnabledCalls++; return state.enabled.has(cap); },
    enable: (cap) => { state.enabled.add(cap); },
    disable: (cap) => { state.enabled.delete(cap); },
    blendFunc: (s, d) => { state.blendSrcRgb = state.blendSrcA = s; state.blendDstRgb = state.blendDstA = d; },
    blendFuncSeparate: (sr, dr, sa, da) => { state.blendSrcRgb = sr; state.blendDstRgb = dr; state.blendSrcA = sa; state.blendDstA = da; },
    depthFunc: (f) => { state.depthFunc = f; },
    depthMask: (m) => { state.depthMask = m; },
    cullFace: (f) => { state.cullFace = f; },
    frontFace: (f) => { state.frontFace = f; },
    getParameter: (p) => {
      state.getParamCalls++;
      if (p === 0x846d) return [1, 64];
      if (p === 0x80c9) return state.blendSrcRgb;
      if (p === 0x80c8) return state.blendDstRgb;
      if (p === 0x80cb) return state.blendSrcA;
      if (p === 0x80ca) return state.blendDstA;
      if (p === 0x0b74) return state.depthFunc;
      if (p === 0x0b72) return state.depthMask;
      if (p === 0x0b45) return state.cullFace;
      if (p === 0x0b46) return state.frontFace;
      return null;
    },
    drawArrays: (mode, _first, count) => { state.draws.push({ kind: 'arrays', mode, count }); },
    drawElementsInstanced: (mode, count, _type, _off, inst) => { state.draws.push({ kind: 'inst', mode, count, inst }); },
  };
  return { gl, state };
}

await test('overlays: fused-first skeletons, calib balls, XR gizmos, gravity, GL state restore, dispose', () => {
  const { gl, state } = makeMockWebGL2();
  const ov = new Overlays(gl);
  assert.equal(COCO17_BONES.length, 16);
  for (const src of state.shaders) {
    assert.ok(src.startsWith('#version 300 es\n'));
    assert.ok(!src.includes('\u2014'));
  }

  const ctx = {
    gl,
    viewProj: m4Identity(),
    camPos: [0, 1.5, 3],
    projScale: 600,
    dpr: 1,
    captureMat: m4Translate(0, 0.1, 0),
    directOutput: true,
    exposure: 1.2,
    isReflection: false,
    isXr: false,
  };

  // Minimal COCO-17 skeleton on sensor 0 + fused.
  const joints = {
    '0': [0, 1.6, 0, 0.9],
    '5': [-0.2, 1.4, 0, 0.9],
    '6': [0.2, 1.4, 0, 0.9],
    '9': [-0.3, 1.0, 0, 0.8],
    '10': [0.3, 1.0, 0, 0.8],
    '11': [-0.12, 0.95, 0, 0.9],
    '12': [0.12, 0.95, 0, 0.9],
  };
  ov.updateLiveSkeleton(0, joints, 1000);
  ov.updateLiveSkeleton('fused', joints, 1000);
  const raw = ov.getRawSkeletons();
  assert.equal(raw.has(0), true);
  assert.equal(raw.has('fused'), false);

  // While fused is fresh, only 7 joints drawn (per-sensor hidden).
  state.draws.length = 0;
  ov.render(ctx, { showSkeleton: true, perCameraSkeletons: false, nowMs: 1100 });
  const pts1 = state.draws.find((d) => d.mode === gl.POINTS);
  assert.equal(pts1.count, 7);
  assert.equal(state.uniforms.uDirectOutput, 1.0);
  assertClose(state.uniforms.uDirectExposure, 1.2, 1e-6);

  // With perCameraSkeletons=true, both sensor 0 and fused draw (14 joints).
  state.draws.length = 0;
  ov.render(ctx, { showSkeleton: true, perCameraSkeletons: true, nowMs: 1100 });
  assert.equal(state.draws.find((d) => d.mode === gl.POINTS).count, 14);

  // Once fused expires (after FUSED_ACTIVE_MS) and sensor 0 is refreshed, sensor 0 returns!
  ov.updateLiveSkeleton(0, joints, 1000 + FUSED_ACTIVE_MS + 10);
  state.draws.length = 0;
  ov.render(ctx, { showSkeleton: true, perCameraSkeletons: false, nowMs: 1000 + FUSED_ACTIVE_MS + 20 });
  assert.equal(state.draws.find((d) => d.mode === gl.POINTS).count, 7);

  // Calib balls + XR gizmos + remote peer + gravity.
  ov.clearSkeletons();
  ov.setCalibBalls({
    '0': { c: [0, 1, 0], rms: 0.002, n: 100, still: false, cap: false },
    '1': { c: [0.2, 1, 0], rms: 0.002, n: 100, still: true, cap: false },
    '2': { c: [0.4, 1, 0], rms: 0.002, n: 100, still: true, cap: true },
  }, 0.10, 5000);
  ov.setLocalXrGizmo({
    visible: true,
    offset: { x: 0, y: 0, z: 0, yaw: 0.3 },
    bounds: null,
    head: { p: [0, 1.6, 0], q: [0, 0, 0, 1] },
    controllers: [{ p: [-0.3, 1.1, -0.2], q: [0, 0, 0, 1] }, { p: [0.3, 1.1, -0.2] }],
    highlight: 'ready',
    breadcrumbs: [{ xrWorld: [0, 1.6, 0], bodyWorld: [0.1, 1.6, 0.1], source: 'skeleton' }],
  });
  ov.updateRemoteXrPose(7, {
    head: { p: [1, 1.6, 0], q: [0, 0, 0, 1] },
    ctl: [{ p: [0.8, 1.1, 0] }, null],
    rect: [[-1, 0.004, -1], [1, 0.004, -1], [1, 0.004, 1], [-1, 0.004, 1]],
  }, 5000);
  ov.setGravityVectors([{ origin: [1, 1.2, 1], down: [0, -1, 0], color: [0.3, 0.88, 1] }]);

  // Desktop pass: 3 calib balls + 2 local ctl + 2 breadcrumbs + 1 remote ctl = 8 spheres; 2 headsets (2 * 72 tri verts = 144).
  state.draws.length = 0;
  ov.render(ctx, { showXrGizmo: true, showGravity: true, nowMs: 5100 });
  assert.equal(state.draws.find((d) => d.kind === 'inst').inst, 8);
  assert.equal(state.draws.find((d) => d.kind === 'arrays' && d.mode === gl.TRIANGLES).count, 144);

  // XR pass: local headset hidden, only remote headset drawn (72 tri verts).
  state.draws.length = 0;
  ov.render({ ...ctx, isXr: true }, { showXrGizmo: true, showGravity: false, nowMs: 5100 });
  assert.equal(state.draws.find((d) => d.kind === 'arrays' && d.mode === gl.TRIANGLES).count, 72);

  // GL state restored cleanly.
  assert.equal(state.enabled.has(gl.BLEND), false);
  assert.equal(state.enabled.has(gl.DEPTH_TEST), true);
  assert.equal(state.enabled.has(gl.CULL_FACE), false);
  assert.equal(state.depthMask, true);
  assert.equal(state.depthFunc, 0x0201);
  assert.equal(state.blendSrcRgb, 1);
  assert.equal(state.blendDstRgb, 0);

  // Expiry: calib balls expire after 2.5 s, remote XR after 5 s.
  ov.setLocalXrGizmo(null);
  state.draws.length = 0;
  ov.render(ctx, { showXrGizmo: true, nowMs: 5000 + CALIB_BALL_STALE_MS + 10 });
  assert.equal(state.draws.find((d) => d.kind === 'inst').inst, 1); // only remote ctl remains
  state.draws.length = 0;
  ov.render(ctx, { showXrGizmo: true, nowMs: 5000 + REMOTE_XR_TIMEOUT_MS + 10 });
  assert.equal(state.draws.length, 0);

  // setCalibBalls(null) clears immediately.
  ov.setCalibBalls({ '0': { c: [0, 1, 0] } }, 0.1, 20000);
  ov.setCalibBalls(null);
  state.draws.length = 0;
  ov.render(ctx, { nowMs: 20001 });
  assert.equal(state.draws.length, 0);

  ov.dispose();
  assert.equal(state.deleted.vao, 3);
  assert.equal(state.deleted.prog, 3);
  assert.equal(state.deleted.buf, 5);
});

await test('Phase 1: XR fixedFoveation & antialias option + Overlays stereo prepare/render hoist & zero GL readbacks', async () => {
  // 1. XR fixedFoveation default (0.75) + runtime update + antialias: false option.
  let activeSess = null;
  const mockXr = {
    isSessionSupported: async (m) => m === 'immersive-vr',
    requestSession: async () => {
      activeSess = new MockXRSession({ supportLocalFloor: true });
      return activeSess;
    },
  };
  const glStub = { makeXRCompatible: async () => {} };
  const prevNav = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  const prevLayer = globalThis.XRWebGLLayer;
  Object.defineProperty(globalThis, 'navigator', { value: { xr: mockXr }, configurable: true });
  globalThis.XRWebGLLayer = MockXRWebGLLayer;
  try {
    const xr = new XRController(glStub, { antialias: false, fixedFoveation: 0.75 });
    assert.equal(xr.getAntialias(), false);
    assert.equal(xr.getFixedFoveation(), 0.75);
    await xr.enter(() => {});
    const layer = activeSess.renderState.baseLayer;
    assert.equal(layer.opts.antialias, false, 'XRWebGLLayer must honor antialias: false');
    assert.equal(layer.fixedFoveation, 0.75, 'XRWebGLLayer must apply fixedFoveation');
    xr.setFixedFoveation(1.5);
    assert.equal(xr.getFixedFoveation(), 1.0);
    assert.equal(layer.fixedFoveation, 1.0);
    await xr.exit();
  } finally {
    if (prevNav) Object.defineProperty(globalThis, 'navigator', prevNav);
    else delete globalThis.navigator;
    if (prevLayer === undefined) delete globalThis.XRWebGLLayer;
    else globalThis.XRWebGLLayer = prevLayer;
  }

  // 2. Overlays.prepare() uploads once across 2 stereo eyes and issues 0 GL readbacks during render().
  const { gl, state } = makeMockWebGL2();
  const ov = new Overlays(gl);
  const joints = {
    '0': [0, 1.6, 0, 0.9],
    '5': [-0.2, 1.4, 0, 0.9],
    '6': [0.2, 1.4, 0, 0.9],
    '11': [-0.12, 0.95, 0, 0.9],
    '12': [0.12, 0.95, 0, 0.9],
  };
  ov.updateLiveSkeleton('fused', joints, 1000);
  ov.setCalibBalls({ '0': { c: [0, 1, 0], rms: 0.002, n: 100, still: true, cap: false } }, 0.1, 1000);
  ov.setGravityVectors([{ origin: [1, 1.2, 1], down: [0, -1, 0], color: [0.3, 0.88, 1] }]);

  const ctx = {
    viewProj: m4Identity(),
    camPos: [0, 1.6, 2.5],
    projScale: 800,
    dpr: 1,
    captureMat: m4Identity(),
    directOutput: true,
    exposure: 1.0,
    isXr: true,
    isReflection: false,
  };

  state.uploads.length = 0;
  state.draws.length = 0;
  state.getParamCalls = 0;
  state.isEnabledCalls = 0;

  const hasContent = ov.prepare(ctx, { showSkeleton: true, showXrGizmo: false, showGravity: true, nowMs: 1100 });
  assert.equal(hasContent, true);
  const uploadsAfterPrepare = state.uploads.length;
  assert.ok(uploadsAfterPrepare > 0 && uploadsAfterPrepare <= 3, 'prepare() packs color + sphere + joint uploads');

  // Render left and right stereo eyes with prepared: true -> ZERO extra uploads, ZERO GL readbacks.
  ov.render(ctx, { showSkeleton: true, showXrGizmo: false, showGravity: true, nowMs: 1100, prepared: true });
  const drawsEye0 = state.draws.length;
  assert.ok(drawsEye0 >= 3);
  ov.render(ctx, { showSkeleton: true, showXrGizmo: false, showGravity: true, nowMs: 1100, prepared: true });
  assert.equal(state.draws.length, drawsEye0 * 2, 'second eye draws same geometry');
  assert.equal(state.uploads.length, uploadsAfterPrepare, 'stereo eyes must perform 0 extra VBO uploads');
  assert.equal(state.getParamCalls, 0, 'zero gl.getParameter readbacks during prepare/render');
  assert.equal(state.isEnabledCalls, 0, 'zero gl.isEnabled readbacks during prepare/render');

  ov.dispose();
  assert.equal(state.deleted.buf, 5);
});

await test('math3d rotation helpers + detectFloorPlaneAtSeed + upside-down Z-roll snap', () => {
  assert.equal(parseRotationMode('auto'), 'auto');
  assert.equal(parseRotationMode(-90), 270);
  assert.equal(parseRotationMode('180'), 180);
  assert.equal(parseRotationMode(45), null);
  assert.equal(parseRotationMode(true), null);
  assert.equal(normalizeRotationCw(-90), 270);
  assert.equal(normalizeRotationCw('bad'), 0);

  assert.equal(rotationFromGravityView([0, -1, 0]), 0);
  assert.equal(rotationFromGravityView([1, 0, 0]), 90);
  assert.equal(rotationFromGravityView([0, 1, 0]), 180);
  assert.equal(rotationFromGravityView([-1, 0, 0]), 270);
  assert.equal(rotationFromGravityView([0.05, 0.05, -0.99]), null);

  assert.equal(rollPoseForRotation(0), null);
  for (const r of [90, 180, 270]) {
    const pose = rollPoseForRotation(r);
    const m = m4FromRtRowMajor(pose.R, pose.t);
    const gOut = m4TransformDir(m, gravityViewForRotation(r));
    assertClose(gOut[0], 0, 1e-6);
    assertClose(gOut[1], -1, 1e-6);
    assertClose(gOut[2], 0, 1e-6);
    const fwd = m4TransformDir(m, [0, 0, -1]);
    assertClose(fwd[0], 0, 1e-6);
    assertClose(fwd[1], 0, 1e-6);
    assertClose(fwd[2], -1, 1e-6);
  }

  // effectiveGravityView keeps agreeing pitched IMU, overrides 90-deg-wrong or missing IMU.
  const pitched = v3Norm([0.92, 0.05, -0.38]);
  const kept = effectiveGravityView(pitched, 90);
  assertClose(kept[2], pitched[2], 1e-6);
  assert.deepEqual(effectiveGravityView([0, -1, 0], 90), [1, 0, 0]);
  assert.deepEqual(effectiveGravityView(null, 270), [-1, 0, 0]);

  // detectFloorPlaneAtSeed fits a sideways floor (x = +1.2, camera at origin) even with wrong upHint.
  const rng = makeRng(42);
  const pts = [];
  for (let i = 0; i < 600; i++) {
    pts.push(1.2 + randGauss(rng) * 0.004, (rng() - 0.5) * 2.4, -1.0 - rng() * 2.0);
  }
  // Add a nearby dense wall at y = 0.6 and random clutter.
  for (let i = 0; i < 600; i++) {
    pts.push((rng() - 0.5) * 2.0, 0.6 + randGauss(rng) * 0.004, -1.0 - rng() * 2.0);
  }
  const buf = new Float32Array(pts);
  const plane = detectFloorPlaneAtSeed(buf, buf.length / 3, [1.2, 0.0, -2.0], {
    cameraOrigin: [0, 0, 0],
    upHint: [0, 1, 0], // deliberately 90 deg wrong
  });
  assert.ok(plane, 'seeded floor plane should be found without IMU gating');
  assertClose(plane.normal[0], -1, 0.02, 'normal must point toward camera at origin');
  assertClose(plane.normal[1], 0, 0.02);
  assertClose(plane.normal[2], 0, 0.02);
  assert.ok(plane.inliers >= 500);

  // Upside-down floor snap rolls 180 deg around Z, keeping -Z forward.
  const snap = computeFloorSnapTransform({ normal: [1e-7, -1, 0], point: [0, 1.3, -2] }, null, 0);
  const fwdAfter = m4TransformDir(snap, [0, 0, -1]);
  assertClose(fwdAfter[2], -1, 1e-4, 'upside-down snap must preserve -Z forward');
  const ptAfter = m4TransformPoint(snap, [0, 1.3, -2]);
  assertClose(ptAfter[1], 0, 1e-5);
});

console.log(`ALL ${passed} TESTS PASSED`);
