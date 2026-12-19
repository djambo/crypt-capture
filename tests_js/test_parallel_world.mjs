// Comprehensive Node 22 unit tests for parallel_paths.js and world_morph.js.
// Covers mock WebGL2 lifecycle, zero per-frame buffer churn, GL state restoration,
// GLSL ES 3.00 static lint, C0/C1 fork continuity at t=0, 6-zone bone skinning parity,
// radial world-morph wave progression, and zero em-dash check.
// Run: node tests_js/test_parallel_world.mjs

import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  BODY_ZONES,
  BODY_ZONE_COUNT,
  BRANCH_STYLES,
  CLONE_BLEND_STYLES,
  MAX_CLONE_POINTS,
  MAX_CLONES,
  PARALLEL_CLONE_FS,
  PARALLEL_CLONE_VS,
  ParallelPathLayer,
  buildZoneMatrices,
  computeBodyZoneWeights,
  evaluateBranchPose,
  skinVertices,
  subsamplePointCloud,
} from '../web/js/engine/parallel_paths.js';

import {
  WORLD_MORPH_PRESETS,
  WORLD_MORPH_PRESET_IDS,
  WORLD_MORPH_PRESET_NAMES,
  WorldMorphController,
} from '../web/js/engine/world_morph.js';

import { m4Identity } from '../web/js/engine/math3d.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..');

let passed = 0;
function test(name, fn) {
  fn();
  passed++;
  console.log(`PASS  ${name}`);
}

function approx(actual, expected, tol = 1e-4, msg = '') {
  assert.ok(
    Math.abs(actual - expected) <= tol,
    `${msg ? msg + ': ' : ''}expected ${expected} +/- ${tol}, got ${actual}`
  );
}

// ---------------------------------------------------------------------------
// GLSL ES 3.00 static lint helpers
// ---------------------------------------------------------------------------

function stripGlslComments(src) {
  return src
    .replace(/\/\*[\s\S]*?\*\//g, '')
    .replace(/\/\/[^\n]*/g, '');
}

function checkBalanced(code, label) {
  const pairs = { '(': ')', '{': '}', '[': ']' };
  const closers = new Set([')', '}', ']']);
  const stack = [];
  for (let i = 0; i < code.length; i++) {
    const ch = code[i];
    if (pairs[ch]) {
      stack.push(pairs[ch]);
    } else if (closers.has(ch)) {
      const want = stack.pop();
      assert.equal(ch, want, `${label}: mismatched delimiter '${ch}' at offset ${i}`);
    }
  }
  assert.equal(stack.length, 0, `${label}: unclosed delimiters: ${stack.join('')}`);
}

function extractUniforms(code) {
  const out = [];
  const re = /\buniform\s+(?:(?:lowp|mediump|highp)\s+)?([A-Za-z_]\w*)\s+([A-Za-z_]\w*)(?:\s*\[\s*([^\]]+)\s*\])?\s*;/g;
  let m;
  while ((m = re.exec(code)) !== null) {
    out.push({ type: m[1], name: m[2], arraySize: m[3] ?? null });
  }
  return out;
}

function extractTopLevelIo(code, qualifier) {
  const out = [];
  const re = new RegExp(
    `(?:^|[;\\n])\\s*(?:layout\\s*\\([^)]*\\)\\s*)?(?:(?:flat|smooth|centroid)\\s+)*${qualifier}\\s+(?:(?:lowp|mediump|highp)\\s+)?([A-Za-z_]\\w*)\\s+([A-Za-z_]\\w*)\\s*;`,
    'g'
  );
  let m;
  while ((m = re.exec(code)) !== null) {
    out.push({ type: m[1], name: m[2] });
  }
  return out;
}

function lintGlsl(name, src, { stage, expectDirectOut }) {
  assert.equal(typeof src, 'string', `${name} must be a string`);
  assert.ok(src.startsWith('#version 300 es\n'), `${name} must start with #version 300 es`);
  assert.ok(src.includes('precision highp float;'), `${name} missing highp float`);
  assert.ok(src.includes('precision highp int;'), `${name} missing highp int`);
  assert.ok(src.includes('precision highp sampler2D;'), `${name} missing highp sampler2D`);

  const code = stripGlslComments(src);
  checkBalanced(code, name);

  for (const tok of ['attribute', 'varying', 'texture2D', 'gl_FragColor']) {
    assert.ok(!new RegExp(`\\b${tok}\\b`).test(code), `${name} has GLSL 1.00 token '${tok}'`);
  }
  assert.ok(!/\bnormalize\s*\(/.test(code), `${name} must use safeNormalize() instead of normalize()`);

  const uniforms = extractUniforms(code);
  const seen = new Set();
  for (const u of uniforms) {
    assert.ok(!seen.has(u.name), `${name} duplicates uniform '${u.name}'`);
    seen.add(u.name);
  }

  const fnRe = /(?:^|[\n;}])\s*(?:void|bool|int|uint|float|[biu]?vec[234]|mat[234](?:x[234])?)\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*\{/g;
  const seenFns = new Set();
  let fm;
  while ((fm = fnRe.exec(code)) !== null) {
    assert.ok(!seenFns.has(fm[1]), `${name} duplicates function '${fm[1]}'`);
    seenFns.add(fm[1]);
    assert.ok(!/\[[^\]]*\]/.test(fm[2]), `${name}: function '${fm[1]}' has array parameter`);
  }
  assert.ok(seenFns.has('main'), `${name} missing main()`);

  const ssRe = /\bsmoothstep\s*\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,/g;
  let sm;
  while ((sm = ssRe.exec(code)) !== null) {
    assert.ok(Number(sm[1]) < Number(sm[2]), `${name}: inverted smoothstep(${sm[1]}, ${sm[2]}, ...)`);
  }

  if (stage === 'vs') {
    const outs = extractTopLevelIo(code, 'out');
    assert.ok(outs.length <= 6, `${name} too many VS outs (${outs.length})`);
    assert.ok(!seen.has('uDirectOutput'), `${name} VS must not declare uDirectOutput`);
  } else {
    const ins = extractTopLevelIo(code, 'in');
    assert.ok(ins.length <= 6, `${name} too many FS ins (${ins.length})`);
    const outs = extractTopLevelIo(code, 'out');
    assert.equal(outs.length, 1, `${name} FS must declare 1 out`);
    assert.equal(seen.has('uDirectOutput'), expectDirectOut, `${name} uDirectOutput mismatch`);
  }
}

// ---------------------------------------------------------------------------
// Synthetic human cloud + COCO-17 skeleton fixtures
// ---------------------------------------------------------------------------

function makeStandingSkeleton(cx = 0, cz = 0) {
  // Facing +Z (heading = 0): subject left is +X, subject right is -X.
  return {
    0: [cx, 1.62, cz + 0.08],      // nose
    1: [cx + 0.03, 1.65, cz + 0.06],
    2: [cx - 0.03, 1.65, cz + 0.06],
    3: [cx + 0.07, 1.63, cz],
    4: [cx - 0.07, 1.63, cz],
    5: [cx + 0.21, 1.42, cz],      // left shoulder
    6: [cx - 0.21, 1.42, cz],      // right shoulder
    7: [cx + 0.28, 1.14, cz],      // left elbow
    8: [cx - 0.28, 1.14, cz],      // right elbow
    9: [cx + 0.32, 0.88, cz + 0.04], // left wrist
    10: [cx - 0.32, 0.88, cz + 0.04], // right wrist
    11: [cx + 0.11, 0.92, cz],     // left hip
    12: [cx - 0.11, 0.92, cz],     // right hip
    13: [cx + 0.12, 0.48, cz],     // left knee
    14: [cx - 0.12, 0.48, cz],     // right knee
    15: [cx + 0.12, 0.06, cz],     // left ankle
    16: [cx - 0.12, 0.06, cz],     // right ankle
  };
}

function makeStandingHumanCloud(cx = 0, cz = 0) {
  // 6 canonical landmark probes + extra body volume points.
  const pts = [
    [cx, 1.16, cz],                // 0: torso center
    [cx, 1.64, cz + 0.02],         // 1: head
    [cx + 0.32, 1.02, cz],         // 2: left arm
    [cx - 0.32, 1.02, cz],         // 3: right arm
    [cx + 0.12, 0.28, cz],         // 4: left leg
    [cx - 0.12, 0.28, cz],         // 5: right leg
    [cx, 0.02, cz],                // 6: floor bound minY
    [cx, 1.72, cz],                // 7: crown bound maxY
    [cx + 0.05, 1.25, cz + 0.05],  // 8: upper torso
    [cx - 0.05, 1.05, cz - 0.04],  // 9: lower torso
  ];
  const positions = new Float32Array(pts.length * 3);
  const rgb = new Uint8Array(pts.length * 3);
  for (let i = 0; i < pts.length; i++) {
    positions[i * 3] = pts[i][0];
    positions[i * 3 + 1] = pts[i][1];
    positions[i * 3 + 2] = pts[i][2];
    rgb[i * 3] = 80 + i * 15;
    rgb[i * 3 + 1] = 120 + i * 10;
    rgb[i * 3 + 2] = 180;
  }
  return { positions, rgb, count: pts.length };
}

function createMockGl() {
  let nextId = 1;
  const st = {
    enabled: new Set(['DEPTH_TEST']),
    depthMask: true,
    depthFunc: 'LESS',
    blendSrcRgb: 'ONE',
    blendDstRgb: 'ZERO',
    blendSrcAlpha: 'ONE',
    blendDstAlpha: 'ZERO',
    blendEq: 'FUNC_ADD',
    boundVao: null,
    draws: [],
    bufferDataCalls: 0,
    bufferSubDataCalls: 0,
    getParamCalls: 0,
    isEnabledCalls: 0,
    uniformWrites: [],
    deleted: { buf: 0, vao: 0, prog: 0 },
  };
  return {
    VERTEX_SHADER: 'VS',
    FRAGMENT_SHADER: 'FS',
    COMPILE_STATUS: 'COMPILE_STATUS',
    LINK_STATUS: 'LINK_STATUS',
    ACTIVE_UNIFORMS: 'ACTIVE_UNIFORMS',
    ARRAY_BUFFER: 'ARRAY_BUFFER',
    STATIC_DRAW: 'STATIC_DRAW',
    DYNAMIC_DRAW: 'DYNAMIC_DRAW',
    FLOAT: 'FLOAT',
    UNSIGNED_BYTE: 'UNSIGNED_BYTE',
    POINTS: 'POINTS',
    DEPTH_TEST: 'DEPTH_TEST',
    BLEND: 'BLEND',
    CULL_FACE: 'CULL_FACE',
    LESS: 'LESS',
    LEQUAL: 'LEQUAL',
    ONE: 'ONE',
    ZERO: 'ZERO',
    SRC_ALPHA: 'SRC_ALPHA',
    ONE_MINUS_SRC_ALPHA: 'ONE_MINUS_SRC_ALPHA',
    FUNC_ADD: 'FUNC_ADD',
    BACK: 'BACK',
    CCW: 'CCW',
    ALIASED_POINT_SIZE_RANGE: 'APSR',
    _state: st,
    createShader: () => ({ id: nextId++, src: '' }),
    shaderSource(sh, src) { sh.src = src; },
    compileShader() {},
    getShaderParameter: () => true,
    getShaderInfoLog: () => '',
    deleteShader() {},
    createProgram: () => ({ id: nextId++, shaders: [], uniforms: [] }),
    attachShader(p, sh) { p.shaders.push(sh); },
    linkProgram(p) {
      const names = new Set();
      for (const sh of p.shaders) {
        for (const u of extractUniforms(stripGlslComments(sh.src))) {
          names.add(u.arraySize ? `${u.name}[0]` : u.name);
        }
      }
      p.uniforms = Array.from(names);
    },
    getProgramParameter(p, k) {
      if (k === 'LINK_STATUS') return true;
      if (k === 'ACTIVE_UNIFORMS') return p.uniforms.length;
      return 0;
    },
    getActiveUniform: (p, i) => ({ name: p.uniforms[i] }),
    getUniformLocation: (p, name) => `${p.id}:${name}`,
    getProgramInfoLog: () => '',
    deleteProgram() { st.deleted.prog++; },
    useProgram() {},
    createBuffer: () => ({ id: nextId++ }),
    bindBuffer() {},
    bufferData() { st.bufferDataCalls++; },
    bufferSubData() { st.bufferSubDataCalls++; },
    deleteBuffer() { st.deleted.buf++; },
    createVertexArray: () => ({ id: nextId++ }),
    bindVertexArray(v) { st.boundVao = v; },
    deleteVertexArray() { st.deleted.vao++; },
    enableVertexAttribArray() {},
    disableVertexAttribArray() {},
    vertexAttribPointer() {},
    vertexAttrib3f() {},
    enable(cap) { st.enabled.add(cap); },
    disable(cap) { st.enabled.delete(cap); },
    isEnabled(cap) { st.isEnabledCalls++; return st.enabled.has(cap); },
    depthMask(v) { st.depthMask = v; },
    depthFunc(v) { st.depthFunc = v; },
    blendEquation(eq) { st.blendEq = eq; },
    blendFunc(s, d) {
      st.blendSrcRgb = s; st.blendDstRgb = d;
      st.blendSrcAlpha = s; st.blendDstAlpha = d;
    },
    blendFuncSeparate(sr, dr, sa, da) {
      st.blendSrcRgb = sr; st.blendDstRgb = dr;
      st.blendSrcAlpha = sa; st.blendDstAlpha = da;
    },
    cullFace() {},
    frontFace() {},
    getParameter(k) {
      st.getParamCalls++;
      if (k === 'APSR') return [1, 128];
      return null;
    },
    uniform1f(loc, v) { st.uniformWrites.push([loc.split(':')[1], v]); },
    uniform1i(loc, v) { st.uniformWrites.push([loc.split(':')[1], v]); },
    uniform3f(loc, x, y, z) { st.uniformWrites.push([loc.split(':')[1], [x, y, z]]); },
    uniformMatrix4fv(loc, _t, v) { st.uniformWrites.push([loc.split(':')[1], v.length]); },
    drawArrays(mode, first, count) { st.draws.push({ mode, first, count }); },
  };
}

// ---------------------------------------------------------------------------
// 1. Static hygiene & GLSL ES 3.00 lint
// ---------------------------------------------------------------------------

test('Zero Unicode em-dashes across parallel_paths.js, world_morph.js, and tests', () => {
  for (const rel of [
    'web/js/engine/parallel_paths.js',
    'web/js/engine/world_morph.js',
    'tests_js/test_parallel_world.mjs',
  ]) {
    const raw = fs.readFileSync(path.join(repoRoot, rel), 'utf8');
    assert.ok(!raw.includes('\u2014'), `${rel} must not contain Unicode em-dashes`);
  }
});

test('GLSL ES 3.00 static lint and VS/FS interface match on PARALLEL_CLONE shaders', () => {
  lintGlsl('PARALLEL_CLONE_VS', PARALLEL_CLONE_VS, { stage: 'vs', expectDirectOut: false });
  lintGlsl('PARALLEL_CLONE_FS', PARALLEL_CLONE_FS, { stage: 'fs', expectDirectOut: true });

  const vsOuts = new Map(
    extractTopLevelIo(stripGlslComments(PARALLEL_CLONE_VS), 'out').map((x) => [x.name, x.type])
  );
  const fsIns = extractTopLevelIo(stripGlslComments(PARALLEL_CLONE_FS), 'in');
  for (const inp of fsIns) {
    assert.equal(vsOuts.get(inp.name), inp.type, `FS in '${inp.name}' mismatch in VS`);
  }
  assert.ok(PARALLEL_CLONE_VS.includes('uZoneMats[6]'), 'VS must declare 6 zone matrices');
});

// ---------------------------------------------------------------------------
// 2. Body-zone skinning weights (skeleton + automatic fallback)
// ---------------------------------------------------------------------------

test('computeBodyZoneWeights: COCO-17 3D skeleton partitions all 6 body zones accurately', () => {
  const { positions, count } = makeStandingHumanCloud(0.5, -0.3);
  const skeleton = makeStandingSkeleton(0.5, -0.3);
  const res = computeBodyZoneWeights(positions, count, { skeleton });

  assert.equal(res.usedSkeleton, true);
  assert.equal(res.weights.length, count * BODY_ZONE_COUNT);
  assert.equal(res.pivots.length, BODY_ZONE_COUNT);
  approx(res.heading, 0.0, 0.05, 'inferred heading from shoulders + nose');

  // Every vertex weights non-negative and sum to 1.0.
  for (let i = 0; i < count; i++) {
    let sum = 0;
    for (let z = 0; z < BODY_ZONE_COUNT; z++) {
      const w = res.weights[i * BODY_ZONE_COUNT + z];
      assert.ok(Number.isFinite(w) && w >= 0 && w <= 1.0001, `bad weight at v=${i} z=${z}: ${w}`);
      sum += w;
    }
    approx(sum, 1.0, 1e-5, `weight sum at v=${i}`);
  }

  // Verify dominant zone for each canonical landmark vertex 0..5.
  const expectedZones = [
    BODY_ZONES.TORSO,
    BODY_ZONES.HEAD,
    BODY_ZONES.LEFT_ARM,
    BODY_ZONES.RIGHT_ARM,
    BODY_ZONES.LEFT_LEG,
    BODY_ZONES.RIGHT_LEG,
  ];
  for (let i = 0; i < expectedZones.length; i++) {
    const o = i * BODY_ZONE_COUNT;
    let bestZ = 0;
    for (let z = 1; z < BODY_ZONE_COUNT; z++) {
      if (res.weights[o + z] > res.weights[o + bestZ]) bestZ = z;
    }
    assert.equal(bestZ, expectedZones[i], `skeleton vertex ${i} should map to zone ${expectedZones[i]}`);
    assert.ok(res.weights[o + expectedZones[i]] > 0.65, `zone ${expectedZones[i]} weight should be strong`);
  }
});

test('computeBodyZoneWeights: automatic height/lateral fallback works without skeleton', () => {
  const { positions, count } = makeStandingHumanCloud(-0.4, 0.8);
  const res = computeBodyZoneWeights(positions, count, { heading: 0.0 });

  assert.equal(res.usedSkeleton, false);
  assert.equal(res.weights.length, count * BODY_ZONE_COUNT);

  const expectedZones = [
    BODY_ZONES.TORSO,
    BODY_ZONES.HEAD,
    BODY_ZONES.LEFT_ARM,
    BODY_ZONES.RIGHT_ARM,
    BODY_ZONES.LEFT_LEG,
    BODY_ZONES.RIGHT_LEG,
  ];
  for (let i = 0; i < expectedZones.length; i++) {
    const o = i * BODY_ZONE_COUNT;
    let sum = 0;
    let bestZ = 0;
    for (let z = 0; z < BODY_ZONE_COUNT; z++) {
      const w = res.weights[o + z];
      assert.ok(w >= 0 && w <= 1.0001);
      sum += w;
      if (w > res.weights[o + bestZ]) bestZ = z;
    }
    approx(sum, 1.0, 1e-5);
    assert.equal(bestZ, expectedZones[i], `fallback vertex ${i} should map to zone ${expectedZones[i]}`);
  }

  // Verify heading rotation: at heading = PI/2, subject faces +X so subject's left is -Z.
  const rotPos = new Float32Array([
    0, 0.0, 0,       // floor
    0, 1.7, 0,       // top
    0, 1.0, -0.35,   // left arm (in -Z)
    0, 1.0, 0.35,    // right arm (in +Z)
  ]);
  const rotRes = computeBodyZoneWeights(rotPos, 4, { heading: Math.PI / 2, centroid: [0, 0.9, 0] });
  assert.ok(rotRes.weights[2 * 6 + BODY_ZONES.LEFT_ARM] > 0.7, 'rotated left arm');
  assert.ok(rotRes.weights[3 * 6 + BODY_ZONES.RIGHT_ARM] > 0.7, 'rotated right arm');
});

// ---------------------------------------------------------------------------
// 3. C0 and C1 fork continuity + counterfactual path kinematics
// ---------------------------------------------------------------------------

test('evaluateBranchPose: exact C0 and C1 continuity at t=0 for all procedural styles', () => {
  const eps = 1e-4;
  const v0 = [0.6, 0.0, -0.4];

  for (const style of BRANCH_STYLES) {
    // C0 continuity at t=0 (zero velocity and non-zero velocity).
    const p0 = evaluateBranchPose(style, 0.0, { heading: 0.35, initialVelocity: v0 });
    approx(p0.offset[0], 0.0, 1e-12, `${style} C0 dx`);
    approx(p0.offset[1], 0.0, 1e-12, `${style} C0 dy`);
    approx(p0.offset[2], 0.0, 1e-12, `${style} C0 dz`);
    approx(p0.yawDelta, 0.0, 1e-12, `${style} C0 yaw`);
    approx(p0.headYaw, 0.0, 1e-12, `${style} C0 headYaw`);
    approx(p0.leftArmPitch, 0.0, 1e-12, `${style} C0 leftArm`);
    approx(p0.rightArmPitch, 0.0, 1e-12, `${style} C0 rightArm`);
    approx(p0.leftLegPitch, 0.0, 1e-12, `${style} C0 leftLeg`);
    approx(p0.rightLegPitch, 0.0, 1e-12, `${style} C0 rightLeg`);

    // C1 velocity continuity at t=0: (pos(eps) - pos(0)) / eps == v0.
    const pEps = evaluateBranchPose(style, eps, { heading: 0.35, initialVelocity: v0 });
    const dvx = (pEps.offset[0] - p0.offset[0]) / eps;
    const dvy = (pEps.offset[1] - p0.offset[1]) / eps;
    const dvz = (pEps.offset[2] - p0.offset[2]) / eps;
    approx(dvx, v0[0], 1e-2, `${style} C1 vx`);
    approx(dvy, 0.0, 1e-3, `${style} C1 vy`);
    approx(dvz, v0[2], 1e-2, `${style} C1 vz`);
    approx((pEps.yawDelta - p0.yawDelta) / eps, 0.0, 1e-2, `${style} C1 yaw rate`);
    approx((pEps.leftLegPitch - p0.leftLegPitch) / eps, 0.0, 1e-2, `${style} C1 leg rate`);

    // Floor grounding across lifetime: offset[1] >= 0.
    for (let k = 0; k <= 20; k++) {
      const pk = evaluateBranchPose(style, k * 0.25, { heading: 0.0 });
      assert.ok(pk.offset[1] >= 0.0, `${style} dy must stay >= 0 at t=${k * 0.25}`);
      assert.ok(pk.opacity >= 0.0 && pk.opacity <= 1.0);
      assert.ok(pk.dissolve >= 0.0 && pk.dissolve <= 1.0);
    }
  }
});

test('evaluateBranchPose: diverge_left / diverge_right symmetry, pause_look_back, walk_past, and server branches', () => {
  const left = evaluateBranchPose('diverge_left', 2.0, { heading: 0.0 });
  const right = evaluateBranchPose('diverge_right', 2.0, { heading: 0.0 });
  assert.ok(left.offset[0] > 0.3, 'diverge_left moves toward +X (subject left)');
  assert.ok(right.offset[0] < -0.3, 'diverge_right moves toward -X (subject right)');
  approx(left.offset[0], -right.offset[0], 1e-6, 'left/right lateral mirror');
  approx(left.yawDelta, -right.yawDelta, 1e-6, 'left/right yaw mirror');
  assert.ok(left.yawDelta > 0.3);

  // Counter-phase arm/leg swing during gait.
  assert.ok(left.leftLegPitch * left.rightLegPitch <= 0, 'legs swing opposite');
  assert.ok(left.leftArmPitch * left.leftLegPitch <= 0, 'arm swings counter-phase to same-side leg');

  const look = evaluateBranchPose('pause_look_back', 2.2, { heading: 0.0 });
  assert.ok(Math.abs(look.headYaw) > 0.5, 'pause_look_back turns head back');

  const past = evaluateBranchPose('walk_past', 2.0, { heading: 0.0 });
  assert.ok(past.offset[2] > left.offset[2], 'walk_past moves further straight ahead');

  // Server-supplied motion_branch trajectory matching relay-pipeline schema (#57).
  const sk0 = makeStandingSkeleton(0.0, 0.0);
  const sk1 = makeStandingSkeleton(0.4, 0.8);
  sk1[15] = [0.52, 0.08, 1.05]; // left ankle steps forward
  const serverBranch = {
    id: 'branch-1',
    style: 'diverge_left',
    fps: 30,
    horizon_s: 4.0,
    origin: [0.0, 0.92, 0.0],
    velocity: [0.0, 0.0, 0.2],
    heading: 0.0,
    frames: [
      { t: 0.0, root: [0.0, 0.92, 0.0], yaw: 0.0, joints: sk0 },
      { t: 1.0, root: [0.4, 0.94, 0.8], yaw: 0.35, joints: sk1 },
    ],
  };
  const sp0 = evaluateBranchPose(serverBranch, 0.0, { heading: 0.0 });
  approx(sp0.offset[0], 0.0, 1e-6, 'server branch C0 dx');
  approx(sp0.offset[2], 0.0, 1e-6, 'server branch C0 dz');
  approx(sp0.yawDelta, 0.0, 1e-6, 'server branch C0 yaw');
  approx(sp0.leftLegPitch, 0.0, 1e-6, 'server branch C0 leg pitch');

  const spMid = evaluateBranchPose(serverBranch, 0.5, { heading: 0.0 });
  approx(spMid.offset[0], 0.2, 1e-4, 'server branch midpoint x');
  approx(spMid.offset[2], 0.4, 1e-4, 'server branch midpoint z');
  approx(spMid.yawDelta, 0.175, 1e-4, 'server branch midpoint yaw');
  assert.ok(spMid.leftLegPitch > 0.05, 'server branch extracts limb swing from joints');
});

// ---------------------------------------------------------------------------
// 4. Bone skinning parity (buildZoneMatrices + skinVertices)
// ---------------------------------------------------------------------------

test('skinVertices: exact identity at t=0 and coherent limb deformation at t>0', () => {
  const { positions, count } = makeStandingHumanCloud(0.2, -0.1);
  const skeleton = makeStandingSkeleton(0.2, -0.1);
  const skin = computeBodyZoneWeights(positions, count, { skeleton });

  // At t=0, all 6 zone matrices must be Identity and skinVertices must preserve rest pose.
  const pose0 = evaluateBranchPose('diverge_left', 0.0, { heading: skin.heading });
  const mats0 = buildZoneMatrices(pose0, skin.pivots, skin.rootOrigin, skin.heading);
  const id = m4Identity();
  for (let z = 0; z < BODY_ZONE_COUNT; z++) {
    for (let k = 0; k < 16; k++) {
      approx(mats0[z * 16 + k], id[k], 1e-6, `zone ${z} mat[${k}] at t=0`);
    }
  }
  const out0 = skinVertices(positions, skin.weights, mats0, count);
  for (let i = 0; i < count * 3; i++) {
    approx(out0[i], positions[i], 1e-5, `skinned rest pos[${i}] at t=0`);
  }

  // Pure leg swing with zero root offset: left leg vertex moves forward (+Z) and stays >= rest Y.
  const swingPose = {
    offset: [0, 0, 0],
    yawDelta: 0,
    headYaw: 0,
    headPitch: 0,
    torsoPitch: 0,
    torsoTwist: 0,
    leftArmPitch: 0,
    rightArmPitch: 0,
    leftLegPitch: 0.45,
    rightLegPitch: -0.45,
  };
  const matsSwing = buildZoneMatrices(swingPose, skin.pivots, skin.rootOrigin, 0.0);
  const outSwing = skinVertices(positions, skin.weights, matsSwing, count);
  // Vertex 4 is left leg, vertex 5 is right leg.
  assert.ok(outSwing[4 * 3 + 2] > positions[4 * 3 + 2] + 0.15, 'left leg swings forward (+Z)');
  assert.ok(outSwing[5 * 3 + 2] < positions[5 * 3 + 2] - 0.15, 'right leg swings backward (-Z)');
  assert.ok(outSwing[4 * 3 + 1] >= positions[4 * 3 + 1] - 1e-3, 'left leg stays above floor');
  assert.ok(outSwing[5 * 3 + 1] >= positions[5 * 3 + 1] - 1e-3, 'right leg stays above floor');
  // Torso vertex 0 stays stationary when only legs swing.
  approx(outSwing[0], positions[0], 0.02, 'torso stays anchored x');
  approx(outSwing[2], positions[2], 0.02, 'torso stays anchored z');
});

test('subsamplePointCloud: deterministic stratified capping and NaN filtering', () => {
  const n = 100;
  const pos = new Float32Array(n * 3);
  const rgb = new Uint8Array(n * 3);
  for (let i = 0; i < n; i++) {
    pos[i * 3] = i === 10 ? NaN : i * 0.01;
    pos[i * 3 + 1] = 1.0;
    pos[i * 3 + 2] = 0.0;
    rgb[i * 3] = i;
    rgb[i * 3 + 1] = 255 - i;
    rgb[i * 3 + 2] = 128;
  }
  const sub = subsamplePointCloud(pos, rgb, n, 25);
  assert.ok(sub.count <= 25 && sub.count >= 24);
  assert.equal(sub.hasRgb, true);
  for (let i = 0; i < sub.count * 3; i++) {
    assert.ok(Number.isFinite(sub.positions[i]));
  }
});

// ---------------------------------------------------------------------------
// 5. ParallelPathLayer mock-GL lifecycle, zero buffer churn, state restore
// ---------------------------------------------------------------------------

test('ParallelPathLayer: mock-GL fork, zero per-frame buffer churn, blend styles, lifetime, dispose', () => {
  const gl = createMockGl();
  const layer = new ParallelPathLayer(gl, { lifetimeSec: 2.0, loop: false });
  assert.equal(layer.getActiveCount(), 0);

  const { positions, rgb, count } = makeStandingHumanCloud(0, 0);
  const skeleton = makeStandingSkeleton(0, 0);

  const spawned = layer.forkFromCapture({
    positions,
    rgb,
    count,
    skeleton,
    styles: ['diverge_left', 'diverge_right', 'pause_look_back'],
    blendStyle: 'hologram',
  });
  assert.equal(spawned, 3);
  assert.equal(layer.getActiveCount(), 3);
  assert.equal(layer.getPointCount(), count);
  assert.equal(layer.getBlendStyle(), 'hologram');

  // Record buffer upload counts right after fork.
  const dataAfterFork = gl._state.bufferDataCalls;
  const subAfterFork = gl._state.bufferSubDataCalls;
  assert.ok(dataAfterFork >= 4 && subAfterFork >= 4, 'fork uploads snapshot VBOs once');

  // Reset readback counters before steady-state update + render loop.
  gl._state.getParamCalls = 0;
  gl._state.isEnabledCalls = 0;

  const vp = m4Identity();
  for (const style of ['real', 'hologram', 'dissolve']) {
    assert.equal(layer.setBlendStyle(style), true);
    gl._state.draws.length = 0;
    layer.update(0.1);
    layer.render(vp, {
      camPos: [0, 1.6, 3.0],
      projScale: 600,
      dpr: 1.0,
      pointSize: 1.0,
      time: 1.0,
      directOutput: true,
    });
    assert.equal(gl._state.draws.length, 3, `all 3 clones rendered in ${style} mode`);
    assert.equal(gl._state.draws[0].count, count);

    // GL state cleanly restored to canonical defaults.
    assert.equal(gl._state.enabled.has('BLEND'), false, 'BLEND restored disabled');
    assert.equal(gl._state.enabled.has('DEPTH_TEST'), true, 'DEPTH_TEST restored enabled');
    assert.equal(gl._state.depthMask, true, 'depthMask restored true');
    assert.equal(gl._state.depthFunc, 'LESS', 'depthFunc restored LESS');
    assert.equal(gl._state.boundVao, null, 'VAO unbound');
  }

  // Zero per-frame GL buffer churn and zero GL readbacks during update/render.
  assert.equal(gl._state.bufferDataCalls, dataAfterFork, 'zero bufferData during update/render');
  assert.equal(gl._state.bufferSubDataCalls, subAfterFork, 'zero bufferSubData during update/render');
  assert.equal(gl._state.getParamCalls, 0, 'zero gl.getParameter during render');
  assert.equal(gl._state.isEnabledCalls, 0, 'zero gl.isEnabled during render');

  // Non-looping clones expire after lifetimeSec (2.0s).
  for (let i = 0; i < 12; i++) layer.update(0.2);
  assert.equal(layer.getActiveCount(), 0, 'non-looping clones expire cleanly');

  // Looping clones wrap cleanly and stay active indefinitely.
  layer.setLoop(true);
  layer.forkFromCapture({ positions, rgb, count, cloneCount: 2, loop: true, lifetimeSec: 1.5 });
  assert.equal(layer.getActiveCount(), 2);
  for (let i = 0; i < 20; i++) layer.update(0.2);
  assert.equal(layer.getActiveCount(), 2, 'looping clones stay active');

  layer.clear();
  assert.equal(layer.getActiveCount(), 0);

  // Idempotent dispose releases VAO, 4 VBOs, and program.
  layer.dispose();
  const del1 = { ...gl._state.deleted };
  layer.dispose();
  assert.deepEqual(gl._state.deleted, del1);
  assert.equal(del1.vao, 1);
  assert.equal(del1.buf, 4);
  assert.equal(del1.prog, 1);
});

// ---------------------------------------------------------------------------
// 6. WorldMorphController
// ---------------------------------------------------------------------------

test('WorldMorphController: 5 presets, radial wave progression, origin tracking, zero-alloc struct', () => {
  assert.deepEqual(WORLD_MORPH_PRESET_NAMES, ['real', 'obsidian', 'blueprint', 'void', 'mist']);
  for (let i = 0; i < WORLD_MORPH_PRESET_NAMES.length; i++) {
    const name = WORLD_MORPH_PRESET_NAMES[i];
    assert.equal(WORLD_MORPH_PRESET_IDS[name], i);
    assert.equal(WORLD_MORPH_PRESETS[name].id, i);
  }

  const ctrl = new WorldMorphController({ maxRadius: 12.0, waveDurationSec: 1.0, waveWidth: 0.8 });
  assert.equal(ctrl.getPreset(), 'real');
  assert.equal(ctrl.isTransitioning(), false);

  const u0 = ctrl.getUniforms();
  assert.equal(u0.presetId, 0);
  assert.equal(u0.prevPresetId, 0);
  assert.equal(u0.waveRadius, 12.0);
  assert.equal(u0.morphAmount, 1.0);

  // Invalid preset rejected cleanly.
  assert.equal(ctrl.setPreset('nonexistent'), false);
  assert.equal(ctrl.getPreset(), 'real');

  // Trigger radial wave from subject feet at (1.2, -0.7).
  assert.equal(ctrl.setPreset('blueprint', [1.2, -0.7]), true);
  assert.equal(ctrl.getPreset(), 'blueprint');
  assert.equal(ctrl.isTransitioning(), true);

  const uStart = ctrl.getUniforms();
  assert.equal(uStart, u0, 'reuses pre-allocated uniform object (zero alloc)');
  assert.equal(uStart.presetId, WORLD_MORPH_PRESET_IDS.blueprint);
  assert.equal(uStart.prevPresetId, WORLD_MORPH_PRESET_IDS.real);
  assert.equal(uStart.waveRadius, 0.0);
  assert.equal(uStart.waveProgress, 0.0);
  assert.equal(uStart.waveWidth, 0.8);
  approx(uStart.originX, 1.2, 1e-6);
  approx(uStart.originZ, -0.7, 1e-6);

  // Advance wave monotonically to completion.
  let prevR = 0.0;
  let prevP = 0.0;
  for (let step = 0; step < 5; step++) {
    const u = ctrl.update(0.2);
    assert.equal(u, u0, 'update returns reused uniform struct');
    assert.ok(u.waveRadius >= prevR, 'waveRadius must be monotonically non-decreasing');
    assert.ok(u.waveProgress >= prevP, 'waveProgress must be monotonically non-decreasing');
    prevR = u.waveRadius;
    prevP = u.waveProgress;
  }
  const uDone = ctrl.getUniforms();
  assert.equal(ctrl.isTransitioning(), false);
  approx(uDone.waveProgress, 1.0, 1e-6);
  approx(uDone.waveRadius, 12.0, 1e-6);
  assert.equal(uDone.prevPresetId, WORLD_MORPH_PRESET_IDS.blueprint);

  // Morph amount clamping.
  ctrl.setMorphAmount(1.8);
  assert.equal(ctrl.getMorphAmount(), 1.0);
  ctrl.setMorphAmount(-0.5);
  assert.equal(ctrl.getMorphAmount(), 0.0);
  ctrl.setMorphAmount(0.65);
  approx(ctrl.getUniforms().morphAmount, 0.65, 1e-6);

  // Instant switch skips wave animation.
  ctrl.setPreset('void', { x: -0.5, z: 0.4 }, { instant: true });
  assert.equal(ctrl.isTransitioning(), false);
  assert.equal(ctrl.getUniforms().presetId, WORLD_MORPH_PRESET_IDS.void);
  assert.equal(ctrl.getUniforms().prevPresetId, WORLD_MORPH_PRESET_IDS.void);
  approx(ctrl.getUniforms().originX, -0.5, 1e-6);
  approx(ctrl.getUniforms().originZ, 0.4, 1e-6);
});

console.log(`\nALL ${passed} TESTS PASSED`);
