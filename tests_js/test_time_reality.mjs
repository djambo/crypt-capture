// Node v22 unit + static GLSL ES 3.00 lint + mock-WebGL2 + real CprPlayer tests
// for web/js/engine/time_sculpt.js and web/js/engine/perspectives.js.
//
// Run:
//   node tests_js/test_time_reality.mjs

import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { m4Identity, m4Translate, v3Dot, v3Len, v3Norm, v3Sub } from '../web/js/engine/math3d.js';
import { CprPlayer, CPR1_MAGIC } from '../web/js/protocol/cpr.js';
import { CPV1_MAGIC, FLAG_POS, FLAG_RGB } from '../web/js/protocol/cpv.js';
import {
  TIME_TRAIL_MIN_GHOSTS,
  TIME_TRAIL_MAX_GHOSTS,
  TIME_TRAIL_DEFAULT_INTERVAL_SEC,
  TIME_TRAIL_STYLES,
  TIME_TRAIL_VS,
  TIME_TRAIL_FS,
  MAX_ECHO_SLOTS,
  computeGhostAlpha,
  transformEchoPoints,
  TimeTrailLayer,
  MultiEchoManager,
} from '../web/js/engine/time_sculpt.js';
import {
  PERSPECTIVE_MODES,
  DEFAULT_DOLLHOUSE_SCALE,
  MIN_DOLLHOUSE_SCALE,
  MAX_DOLLHOUSE_SCALE,
  dampFactor,
  extractPoseFromSkeleton,
  PerspectiveController,
} from '../web/js/engine/perspectives.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..');

let passed = 0;
let failed = 0;
const failures = [];

async function test(name, fn) {
  try {
    await fn();
    passed++;
    console.log(`PASS  ${name}`);
  } catch (err) {
    failed++;
    failures.push({ name, err });
    console.error(`FAIL  ${name}: ${err && err.stack ? err.stack : err}`);
  }
}

function approx(a, b, eps = 1e-4, msg = '') {
  assert.ok(Math.abs(a - b) <= eps, `${msg} expected ${a} ~= ${b} (eps=${eps})`);
}

function approxVec(a, b, eps = 1e-4, msg = '') {
  assert.equal(a.length, b.length, `${msg} length mismatch`);
  for (let i = 0; i < a.length; i++) {
    approx(a[i], b[i], eps, `${msg}[${i}]`);
  }
}

// ---------------------------------------------------------------------------
// Stateful Mock WebGL2RenderingContext for allocation, readback, & state checks
// ---------------------------------------------------------------------------

function createMockGl() {
  let nextId = 1;
  const enabled = new Set();
  const state = {
    vao: null,
    arrayBuffer: null,
    program: null,
    depthMask: true,
    depthFunc: 0x0201,
    blendSrc: 1,
    blendDst: 0,
    blendEquation: 0x8006,
    cullMode: 0x0405,
    frontFace: 0x0901,
    programsCreated: 0,
    programsDeleted: 0,
    vaosCreated: 0,
    vaosDeleted: 0,
    buffersCreated: 0,
    buffersDeleted: 0,
    bufferDataCalls: 0,
    bufferSubDataCalls: 0,
    getParameterCalls: 0,
    isEnabledCalls: 0,
    draws: [],
    uniforms: new Map(),
    uniformHistory: [],
    attribEnabled: new Map(),
    attribDefaults: new Map(),
  };

  const gl = {
    VERTEX_SHADER: 0x8b31,
    FRAGMENT_SHADER: 0x8b30,
    COMPILE_STATUS: 0x8b81,
    LINK_STATUS: 0x8b82,
    ACTIVE_UNIFORMS: 0x8b86,
    ARRAY_BUFFER: 0x8892,
    DYNAMIC_DRAW: 0x88e8,
    FLOAT: 0x1406,
    UNSIGNED_BYTE: 0x1401,
    BLEND: 0x0be2,
    DEPTH_TEST: 0x0b71,
    CULL_FACE: 0x0b44,
    BACK: 0x0405,
    CCW: 0x0901,
    LESS: 0x0201,
    LEQUAL: 0x0203,
    ZERO: 0,
    ONE: 1,
    SRC_ALPHA: 0x0302,
    ONE_MINUS_SRC_ALPHA: 0x0303,
    FUNC_ADD: 0x8006,
    POINTS: 0,
    ALIASED_POINT_SIZE_RANGE: 0x846d,

    _state: state,
    _enabled: enabled,

    createShader(type) { return { id: nextId++, type, src: '' }; },
    shaderSource(sh, src) { sh.src = src; },
    compileShader() {},
    getShaderParameter() { return true; },
    getShaderInfoLog() { return ''; },
    deleteShader() {},
    createProgram() {
      state.programsCreated++;
      return { id: nextId++, shaders: [], uniforms: [] };
    },
    attachShader(p, sh) { p.shaders.push(sh); },
    linkProgram(p) {
      const names = new Set();
      for (const sh of p.shaders) {
        const clean = sh.src.replace(/\/\/[^\n]*/g, '').replace(/\/\*[\s\S]*?\*\//g, '');
        const re = /\buniform\s+\w+\s+(\w+)(\s*\[\s*\d+\s*\])?\s*;/g;
        let m;
        while ((m = re.exec(clean)) !== null) {
          names.add(m[2] ? `${m[1]}[0]` : m[1]);
        }
      }
      p.uniforms = Array.from(names).map((name) => ({ name }));
    },
    getProgramParameter(p, param) {
      if (param === gl.LINK_STATUS) return true;
      if (param === gl.ACTIVE_UNIFORMS) return p.uniforms.length;
      return 0;
    },
    getProgramInfoLog() { return ''; },
    getActiveUniform(p, idx) { return p.uniforms[idx] || null; },
    getUniformLocation(p, name) { return { progId: p.id, name }; },
    deleteProgram(p) { if (p) state.programsDeleted++; },
    useProgram(p) { state.program = p; },

    createVertexArray() {
      state.vaosCreated++;
      return { id: nextId++ };
    },
    bindVertexArray(vao) { state.vao = vao; },
    deleteVertexArray(vao) { if (vao) state.vaosDeleted++; },

    createBuffer() {
      state.buffersCreated++;
      return { id: nextId++, byteCap: 0 };
    },
    bindBuffer(target, buf) {
      if (target === gl.ARRAY_BUFFER) state.arrayBuffer = buf;
    },
    bufferData(target, sizeOrData) {
      state.bufferDataCalls++;
      if (target === gl.ARRAY_BUFFER && state.arrayBuffer) {
        state.arrayBuffer.byteCap = typeof sizeOrData === 'number'
          ? sizeOrData
          : (sizeOrData ? sizeOrData.byteLength : 0);
      }
    },
    bufferSubData(target, offset, data) {
      state.bufferSubDataCalls++;
      if (target === gl.ARRAY_BUFFER && state.arrayBuffer && data) {
        assert.ok(
          offset + data.byteLength <= state.arrayBuffer.byteCap,
          `bufferSubData overflow: ${offset + data.byteLength} > ${state.arrayBuffer.byteCap}`,
        );
      }
    },
    deleteBuffer(buf) { if (buf) state.buffersDeleted++; },

    vertexAttribPointer() {},
    enableVertexAttribArray(loc) { state.attribEnabled.set(loc, true); },
    disableVertexAttribArray(loc) { state.attribEnabled.set(loc, false); },
    vertexAttrib3f(loc, x, y, z) { state.attribDefaults.set(loc, [x, y, z]); },

    enable(cap) { enabled.add(cap); },
    disable(cap) { enabled.delete(cap); },
    isEnabled(cap) {
      state.isEnabledCalls++;
      return enabled.has(cap);
    },
    getParameter(param) {
      state.getParameterCalls++;
      if (param === gl.ALIASED_POINT_SIZE_RANGE) return new Float32Array([1, 64]);
      return null;
    },
    depthMask(flag) { state.depthMask = Boolean(flag); },
    depthFunc(fn) { state.depthFunc = fn; },
    blendFunc(src, dst) { state.blendSrc = src; state.blendDst = dst; },
    blendFuncSeparate(sRgb, dRgb) { state.blendSrc = sRgb; state.blendDst = dRgb; },
    blendEquation(eq) { state.blendEquation = eq; },
    cullFace(mode) { state.cullMode = mode; },
    frontFace(mode) { state.frontFace = mode; },

    uniform1f(loc, v) {
      if (!loc) return;
      state.uniforms.set(loc.name, v);
      state.uniformHistory.push({ name: loc.name, val: v });
    },
    uniform1i(loc, v) {
      if (!loc) return;
      state.uniforms.set(loc.name, v);
      state.uniformHistory.push({ name: loc.name, val: v });
    },
    uniform3f(loc, x, y, z) {
      if (!loc) return;
      state.uniforms.set(loc.name, [x, y, z]);
    },
    uniformMatrix4fv(loc, transpose, m) {
      if (!loc) return;
      assert.equal(transpose, false);
      state.uniforms.set(loc.name, new Float32Array(m));
    },

    drawArrays(mode, first, count) {
      state.draws.push({
        mode,
        first,
        count,
        vao: state.vao,
        style: state.uniforms.get('uStyle'),
        alpha: state.uniforms.get('uAlpha'),
        ageNorm: state.uniforms.get('uAgeNorm'),
        blendSrc: state.blendSrc,
        blendDst: state.blendDst,
        hasSlice: state.uniforms.get('uHasFreezeSlice'),
        sliceY: state.uniforms.get('uFreezeSliceY'),
      });
    },
  };

  return gl;
}

// ---------------------------------------------------------------------------
// Synthetic CPR1 / CPV1 recording builder for real CprPlayer tests
// ---------------------------------------------------------------------------

function buildCpv1Packet(sensorId, frameId, positions, rgb = null) {
  const count = Math.floor(positions.length / 3);
  const flags = FLAG_POS | (rgb ? FLAG_RGB : 0);
  const posBytes = count * 12;
  const rgbBytes = rgb ? count * 3 : 0;
  const totalBytes = 20 + posBytes + rgbBytes;
  const buf = new ArrayBuffer(totalBytes);
  const dv = new DataView(buf);
  dv.setUint32(0, CPV1_MAGIC, false);
  dv.setUint32(4, flags, true);
  dv.setUint32(8, sensorId, true);
  dv.setUint32(12, frameId, true);
  dv.setUint32(16, count, true);
  new Float32Array(buf, 20, count * 3).set(positions.subarray(0, count * 3));
  if (rgb) {
    new Uint8Array(buf, 20 + posBytes, count * 3).set(rgb.subarray(0, count * 3));
  }
  return new Uint8Array(buf);
}

function buildCpr1Recording(records) {
  let total = 8;
  for (const rec of records) {
    total += 12 + rec.packet.byteLength;
  }
  const buf = new ArrayBuffer(total);
  const dv = new DataView(buf);
  const u8 = new Uint8Array(buf);
  dv.setUint32(0, CPR1_MAGIC, false);
  dv.setUint16(4, 1, true);
  dv.setUint16(6, 0, true);
  let off = 8;
  for (const rec of records) {
    dv.setFloat64(off, rec.t, true);
    dv.setUint32(off + 8, rec.packet.byteLength, true);
    off += 12;
    u8.set(rec.packet, off);
    off += rec.packet.byteLength;
  }
  return buf;
}

// ---------------------------------------------------------------------------
// 1. Static hygiene, syntax, and GLSL ES 3.00 lint tests
// ---------------------------------------------------------------------------

await test('owned JS/MJS files pass node --check and contain zero em-dashes', () => {
  const ownedFiles = [
    path.join(REPO_ROOT, 'web/js/engine/time_sculpt.js'),
    path.join(REPO_ROOT, 'web/js/engine/perspectives.js'),
    path.join(REPO_ROOT, 'tests_js/test_time_reality.mjs'),
  ];
  const emDashRe = /\u2014/;
  const entityRe = /&mdash;|&#8212;|&#x2014;/i;

  for (const file of ownedFiles) {
    execFileSync(process.execPath, ['--check', file], { stdio: 'pipe' });
    const src = fs.readFileSync(file, 'utf8');
    const rel = path.relative(REPO_ROOT, file);
    assert.equal(emDashRe.test(src), false, `Found Unicode em-dash in ${rel}`);
    // Exclude this test file's own regex literal from the entity string check.
    if (!rel.endsWith('test_time_reality.mjs')) {
      assert.equal(entityRe.test(src), false, `Found em-dash HTML entity in ${rel}`);
    }
  }
});

await test('TimeTrailLayer GLSL ES 3.00 shaders pass static lint', () => {
  for (const [label, src] of [['TIME_TRAIL_VS', TIME_TRAIL_VS], ['TIME_TRAIL_FS', TIME_TRAIL_FS]]) {
    assert.ok(src.trimStart().startsWith('#version 300 es'), `${label} missing #version 300 es`);
    assert.ok(src.includes('precision highp float;'), `${label} missing highp float`);
    assert.ok(src.includes('precision highp int;'), `${label} missing highp int`);
    assert.ok(src.includes('precision highp sampler2D;'), `${label} missing highp sampler2D`);
    // Guard against fixed-size array function parameters (mobile driver hazard).
    assert.equal(/\w+\s+\w+\s*\([^)]*\[\s*\d+\s*\][^)]*\)/.test(src), false, `${label} has array param`);
  }
  assert.ok(TIME_TRAIL_FS.includes('encodeSceneColor('), 'FS should support WebXR direct output');
  assert.ok(TIME_TRAIL_FS.includes('encodeAdditiveColor('), 'FS should support WebXR additive output');
  assert.ok(TIME_TRAIL_FS.includes('uFreezeSliceY'), 'FS should expose uFreezeSliceY uniform');
});

// ---------------------------------------------------------------------------
// 2. Pure math helpers
// ---------------------------------------------------------------------------

await test('computeGhostAlpha decays monotonically and clamps cleanly', () => {
  assert.equal(computeGhostAlpha(0, 0, 0.8), 0);
  assert.equal(computeGhostAlpha(-1, 5, 0.8), 0);
  assert.equal(computeGhostAlpha(5, 5, 0.8), 0);
  assert.equal(computeGhostAlpha(NaN, 5, 0.8), 0);
  approx(computeGhostAlpha(0, 1, 0.75), 0.75, 1e-6);
  approx(computeGhostAlpha(0, 1, 2.5), 1.0, 1e-6);
  assert.equal(computeGhostAlpha(0, 6, 0), 0);
  assert.equal(computeGhostAlpha(0, 6, -0.5), 0);

  const count = 8;
  const base = 0.8;
  let prev = Infinity;
  for (let age = 0; age < count; age++) {
    const a = computeGhostAlpha(age, count, base);
    assert.ok(a > 0 && a <= base + 1e-9, `alpha(${age})=${a} out of (0, ${base}]`);
    assert.ok(a < prev, `alpha(${age})=${a} should be strictly < prev=${prev}`);
    prev = a;
  }
  approx(computeGhostAlpha(0, count, base), base, 1e-6);
});

await test('transformEchoPoints applies mirror and XZ offset in Y-up meters (and in-place)', () => {
  const src = new Float32Array([
    1.0, 1.5, 2.0,
    -0.5, 0.2, -1.0,
  ]);
  const dst = new Float32Array(6);

  transformEchoPoints(src, dst, 2, 0.75, -0.5, false);
  approxVec(dst, [1.75, 1.5, 1.5, 0.25, 0.2, -1.5], 1e-6, 'translate');

  transformEchoPoints(src, dst, 2, 0.75, -0.5, true);
  approxVec(dst, [-0.25, 1.5, 1.5, 1.25, 0.2, -1.5], 1e-6, 'mirror+translate');

  // Verify in-place mutation safety (src === dst).
  const inplace = new Float32Array([2.0, 1.1, 3.0]);
  transformEchoPoints(inplace, inplace, 1, 1.0, -2.0, true);
  approxVec(inplace, [-1.0, 1.1, 1.0], 1e-6, 'in-place');

  // Verify count > buffer bounds clamps safely without throwing.
  const tiny = new Float32Array(3);
  transformEchoPoints(src, tiny, 100, 0, 0, false);
  approxVec(tiny, [1.0, 1.5, 2.0], 1e-6, 'clamped count');
});

// ---------------------------------------------------------------------------
// 3. TimeTrailLayer WebGL2 mock tests
// ---------------------------------------------------------------------------

await test('TimeTrailLayer ring buffer timing, maxGhosts, timeFreeze, and zero per-frame GL allocs', () => {
  const gl = createMockGl();
  const layer = new TimeTrailLayer(gl, {
    enabled: true,
    maxGhosts: 6,
    intervalSec: 0.35,
    style: 'hologram',
    opacity: 0.8,
    maxPointsPerSlot: 256,
  });

  // Constructor pre-allocates 12 trail slots + 1 echo slot (13 VAOs, 26 VBOs, 26 bufferData).
  assert.equal(gl._state.vaosCreated, TIME_TRAIL_MAX_GHOSTS + 1);
  assert.equal(gl._state.buffersCreated, (TIME_TRAIL_MAX_GHOSTS + 1) * 2);
  assert.equal(gl._state.bufferDataCalls, (TIME_TRAIL_MAX_GHOSTS + 1) * 2);
  assert.equal(gl._state.programsCreated, 1);

  const allocSnapshot = {
    vaos: gl._state.vaosCreated,
    bufs: gl._state.buffersCreated,
    bufData: gl._state.bufferDataCalls,
    progs: gl._state.programsCreated,
    getParams: gl._state.getParameterCalls,
    isEnabled: gl._state.isEnabledCalls,
  };

  const pos = new Float32Array([0, 1, 0, 0.2, 1.2, 0.1, -0.2, 0.9, -0.1]);
  const rgb = new Uint8Array([255, 128, 64, 100, 200, 255, 80, 90, 100]);

  // First capture succeeds at t = 0.0.
  assert.equal(layer.capture(pos, rgb, 3, 0.0), true);
  assert.equal(layer.getActiveGhostCount(), 1);

  // Within intervalSec (0.35 s) should be skipped.
  assert.equal(layer.capture(pos, rgb, 3, 0.20), false);
  assert.equal(layer.getActiveGhostCount(), 1);

  // Capture 14 more frames spaced by 0.35 s -> wraps past 12 slots, clamped to maxGhosts=6.
  for (let i = 1; i <= 14; i++) {
    assert.equal(layer.capture(pos, rgb, 3, i * 0.35), true, `capture #${i} should succeed`);
  }
  assert.equal(layer.getActiveGhostCount(), 6);
  const newest = layer.getSnapshotInfo(0);
  const oldest = layer.getSnapshotInfo(5);
  approx(newest.timestampSec, 14 * 0.35, 1e-5, 'newest timestamp');
  approx(oldest.timestampSec, 9 * 0.35, 1e-5, 'oldest timestamp');
  assert.ok(newest.alpha > oldest.alpha, 'newest ghost must have higher alpha than oldest');

  // Raising maxGhosts to 12 reveals up to 12 captured ring slots immediately.
  layer.maxGhosts = 12;
  assert.equal(layer.getActiveGhostCount(), 12);

  // Time freeze stops new captures while preserving existing frozen snapshots.
  layer.timeFreeze = true;
  assert.equal(layer.capture(pos, rgb, 3, 20.0), false);
  approx(layer.getSnapshotInfo(0).timestampSec, 14 * 0.35, 1e-5, 'frozen timestamp unchanged');

  // Render in hologram mode (additive blending) + freezeSliceY active.
  layer.maxGhosts = 4;
  layer.freezeSliceY = 1.15;
  const vp = m4Identity();
  const drawn = layer.render(vp, { time: 2.5, projScale: 700, dpr: 1.5 });
  assert.equal(drawn, 4);
  assert.equal(gl._state.draws.length, 4);

  // Verify painter's order (oldest drawn first -> alpha increases across draw calls).
  for (let i = 1; i < gl._state.draws.length; i++) {
    assert.ok(
      gl._state.draws[i].alpha > gl._state.draws[i - 1].alpha,
      'ghosts should render oldest-to-newest',
    );
  }
  assert.equal(gl._state.draws[0].style, 0);
  assert.equal(gl._state.draws[0].blendSrc, gl.SRC_ALPHA);
  assert.equal(gl._state.draws[0].blendDst, gl.ONE);
  assert.equal(gl._state.draws[0].hasSlice, 1.0);
  approx(gl._state.draws[0].sliceY, 1.15, 1e-6);

  // Verify GL state cleanly restored by restoreDefaultDrawState().
  assert.equal(gl._enabled.has(gl.BLEND), false, 'BLEND must be disabled after render');
  assert.equal(gl._enabled.has(gl.DEPTH_TEST), true, 'DEPTH_TEST must be enabled after render');
  assert.equal(gl._state.depthMask, true, 'depthMask must be restored to true');
  assert.equal(gl._state.depthFunc, gl.LESS, 'depthFunc must be restored to LESS');
  assert.equal(gl._state.vao, null, 'VAO must be unbound after render');

  // Test marble and ghost styles use standard alpha blending.
  gl._state.draws.length = 0;
  layer.render(vp, { style: 'marble' });
  assert.equal(gl._state.draws[0].style, 1);
  assert.equal(gl._state.draws[0].blendDst, gl.ONE_MINUS_SRC_ALPHA);

  gl._state.draws.length = 0;
  layer.render(vp, { style: 'ghost' });
  assert.equal(gl._state.draws[0].style, 2);
  assert.equal(gl._state.draws[0].blendDst, gl.ONE_MINUS_SRC_ALPHA);

  // Downsampling large cloud (> maxPointsPerSlot = 256) must NOT allocate GL buffers.
  layer.timeFreeze = false;
  const bigPos = new Float32Array(1000 * 3);
  for (let i = 0; i < 1000 * 3; i++) bigPos[i] = i * 0.001;
  assert.equal(layer.capture(bigPos, null, 1000, 30.0), true);
  assert.equal(layer.getSnapshotInfo(0).count, 256);

  // Assert ZERO per-frame GL allocations and ZERO synchronous GL readbacks.
  assert.equal(gl._state.vaosCreated, allocSnapshot.vaos, 'no per-frame VAO allocations');
  assert.equal(gl._state.buffersCreated, allocSnapshot.bufs, 'no per-frame VBO allocations');
  assert.equal(gl._state.bufferDataCalls, allocSnapshot.bufData, 'no per-frame bufferData reallocs');
  assert.equal(gl._state.programsCreated, allocSnapshot.progs, 'no per-frame program creates');
  assert.equal(gl._state.getParameterCalls, allocSnapshot.getParams, 'zero GL getParameter readbacks');
  assert.equal(gl._state.isEnabledCalls, allocSnapshot.isEnabled, 'zero GL isEnabled readbacks');

  // Clear resets active count without deleting GPU resources; dispose cleans everything.
  layer.clear();
  assert.equal(layer.getActiveGhostCount(), 0);
  assert.equal(gl._state.buffersDeleted, 0);

  layer.dispose();
  assert.equal(gl._state.vaosDeleted, TIME_TRAIL_MAX_GHOSTS + 1);
  assert.equal(gl._state.buffersDeleted, (TIME_TRAIL_MAX_GHOSTS + 1) * 2);
  assert.equal(gl._state.programsDeleted, 1);
});

// ---------------------------------------------------------------------------
// 4. MultiEchoManager + real CprPlayer tests
// ---------------------------------------------------------------------------

await test('MultiEchoManager manages 1..4 CprPlayer echoes, transforms rooms coords, and computes head poses', () => {
  const recA = buildCpr1Recording([
    {
      t: 0.0,
      packet: buildCpv1Packet(
        0,
        1,
        new Float32Array([
          0.2, 0.2, 0.5,
          0.4, 1.0, 0.5,
          0.3, 1.7, 0.5,
        ]),
        new Uint8Array([255, 0, 0, 0, 255, 0, 0, 0, 255]),
      ),
    },
    {
      t: 0.01,
      packet: buildCpv1Packet(
        1,
        1,
        new Float32Array([0.3, 1.2, 0.6]),
        new Uint8Array([200, 200, 200]),
      ),
    },
    {
      t: 0.5,
      packet: buildCpv1Packet(
        0,
        2,
        new Float32Array([
          0.2, 0.2, 1.0,
          0.4, 1.0, 1.0,
          0.3, 1.7, 1.0,
        ]),
        new Uint8Array([255, 0, 0, 0, 255, 0, 0, 0, 255]),
      ),
    },
  ]);

  const player1 = new CprPlayer({ loop: true });
  player1.load(recA, { id: 'take-1', name: 'Walk A' });

  const player2 = new CprPlayer({ loop: true });
  player2.load(recA, { id: 'take-2', name: 'Walk B' });

  const mgr = new MultiEchoManager();
  assert.equal(mgr.maxSlots, MAX_ECHO_SLOTS);

  const e1 = mgr.addEcho({
    id: 'echo-a',
    name: 'Past Take A',
    player: player1,
    speed: 1.0,
    opacity: 0.75,
    style: 'hologram',
    offsetX: 1.0,
    offsetZ: -0.5,
    mirror: false,
  });
  assert.equal(e1.id, 'echo-a');

  // Echo 2 with mirror=true and explicit skeleton joints.
  const skel = {
    0: [0.0, 1.65, 0.15, 0.95],  // nose facing +Z
    3: [0.08, 1.65, 0.0, 0.9],   // L ear
    4: [-0.08, 1.65, 0.0, 0.9],  // R ear
    5: [0.20, 1.40, 0.0, 0.9],   // L shoulder
    6: [-0.20, 1.40, 0.0, 0.9],  // R shoulder
  };
  const e2 = mgr.addEcho({
    id: 'echo-b',
    name: 'Mirror Take',
    player: player2,
    speed: 2.0,
    opacity: 0.6,
    style: 'ghost',
    offsetX: -1.0,
    offsetZ: 0.25,
    mirror: true,
    skeleton: skel,
  });
  assert.equal(e2.id, 'echo-b');

  // Verify 4-slot cap enforcement.
  const mkDummyPlayer = () => ({ update() {} });
  assert.ok(mgr.addEcho({ id: 'echo-c', player: mkDummyPlayer() }));
  assert.ok(mgr.addEcho({ id: 'echo-d', player: mkDummyPlayer() }));
  assert.equal(mgr.addEcho({ id: 'echo-overflow', player: mkDummyPlayer() }), null);
  assert.equal(mgr.getCount(), 4);

  // Step 0.02 s -> both multi-sensor frames from t=0.0 and t=0.01 emit in echo-a and echo-b.
  const batches = mgr.step(0.02);
  assert.equal(batches.length, 2);

  const b1 = batches.find((b) => b.id === 'echo-a');
  const b2 = batches.find((b) => b.id === 'echo-b');
  assert.equal(b1.count, 4, 'echo-a merges sensor 0 (3 pts) + sensor 1 (1 pt)');
  assert.equal(b2.count, 4, 'echo-b merges sensor 0 (3 pts) + sensor 1 (1 pt)');

  // Check transformed coordinates of first point (0.2, 0.2, 0.5):
  // echo-a: (+1.0, 0, -0.5) => (1.2, 0.2, 0.0)
  approxVec([b1.positions[0], b1.positions[1], b1.positions[2]], [1.2, 0.2, 0.0], 1e-5, 'echo-a pt0');
  // echo-b: mirror X then (-1.0, 0, +0.25) => (-0.2 - 1.0, 0.2, 0.5 + 0.25) = (-1.2, 0.2, 0.75)
  approxVec([b2.positions[0], b2.positions[1], b2.positions[2]], [-1.2, 0.2, 0.75], 1e-5, 'echo-b pt0');

  // Centroid-derived head pose on echo-a.
  const hpA = mgr.getEchoHeadPose('echo-a');
  assert.ok(hpA);
  assert.equal(hpA.source, 'centroid');
  assert.ok(hpA.position[1] > 1.2 && hpA.position[1] <= 1.75, `centroid headY=${hpA.position[1]}`);

  // Skeleton-derived head pose on echo-b (nose at (0, 1.65, 0.15), ears at (+-0.08, 1.65, 0)).
  const hpB = mgr.getEchoHeadPose('echo-b');
  assert.ok(hpB);
  assert.equal(hpB.source, 'skeleton');
  approxVec(hpB.position, [-1.0, 1.65, 0.30], 1e-4, 'echo-b skel head pos');
  approxVec(hpB.forward, [0, 0, 1], 1e-4, 'echo-b skel forward');

  // Default getEchoHeadPose() returns first active echo head pose.
  const hpDefault = mgr.getEchoHeadPose();
  assert.equal(hpDefault.id, 'echo-a');

  // updateEcho transforms cloud immediately on next step even with dt = 0.
  mgr.updateEcho('echo-a', { offsetX: 2.0, mirror: true, opacity: 0.5 });
  const batches2 = mgr.step(0);
  const b1After = batches2.find((b) => b.id === 'echo-a');
  approxVec(
    [b1After.positions[0], b1After.positions[1], b1After.positions[2]],
    [1.8, 0.2, 0.0],
    1e-5,
    'echo-a re-transformed',
  );
  approx(b1After.opacity, 0.5, 1e-6);

  // Verify TimeTrailLayer.renderEchoBatches renders MultiEchoManager output with zero GL allocs.
  const gl = createMockGl();
  const trail = new TimeTrailLayer(gl, { enabled: false, maxPointsPerSlot: 256 });
  const allocsBefore = gl._state.bufferDataCalls;
  const echoDraws = trail.renderEchoBatches(m4Identity(), batches2, { time: 1.0 });
  assert.equal(echoDraws, 2);
  assert.equal(gl._state.bufferDataCalls, allocsBefore, 'renderEchoBatches must not reallocate VBOs');
  assert.equal(gl._enabled.has(gl.BLEND), false, 'GL state restored after renderEchoBatches');
  trail.dispose();

  // removeEcho and clear.
  assert.equal(mgr.removeEcho('echo-a'), true);
  assert.equal(mgr.removeEcho('nonexistent'), false);
  assert.equal(mgr.getCount(), 3);
  mgr.clear();
  assert.equal(mgr.getCount(), 0);
  assert.equal(mgr.getEchoHeadPose(), null);
});

// ---------------------------------------------------------------------------
// 5. PerspectiveController tests
// ---------------------------------------------------------------------------

await test('PerspectiveController supports all 4 modes with smooth damping and zero input mutation', () => {
  const ctrl = new PerspectiveController({ dampRate: 12.0, transitionDurationSec: 0.4 });
  assert.equal(ctrl.getMode(), 'free');
  assert.equal(ctrl.getDollhouseScale(), DEFAULT_DOLLHOUSE_SCALE);

  // Deeply frozen inputs ensure update() never mutates caller objects/arrays.
  const baseCamera = Object.freeze({
    eye: Object.freeze([3.0, 2.0, 4.0]),
    target: Object.freeze([0.0, 0.9, 0.0]),
  });
  const subjectPose = Object.freeze({
    head: Object.freeze([0.5, 1.65, -0.2]),
    torso: Object.freeze([0.5, 1.15, -0.2]),
    position: Object.freeze([0.5, 1.65, -0.2]),
    forward: Object.freeze([0.0, 0.0, 1.0]),
  });
  const echoPose = Object.freeze({
    position: Object.freeze([-1.5, 1.60, 1.8]),
    forward: Object.freeze([0.7, 0.0, -0.7]),
    up: Object.freeze([0.0, 1.0, 0.0]),
  });

  // 1. Free mode.
  const rFree = ctrl.update(0.016, { subjectPose, echoPose, baseCamera });
  assert.equal(rFree.active, false);
  approx(rFree.worldScale, 1.0, 1e-6);
  approx(rFree.transition, 1.0, 1e-6);
  approxVec(rFree.eye, [3.0, 2.0, 4.0], 1e-5, 'free eye');
  approxVec(rFree.target, [0.0, 0.9, 0.0], 1e-5, 'free target');

  // 2. Third-person mode: behind (-Z) and above subject head/torso.
  assert.equal(ctrl.setMode('third_person'), true);
  assert.equal(ctrl.getMode(), 'third_person');
  const rMid = ctrl.update(0.05, { subjectPose, echoPose, baseCamera });
  assert.equal(rMid.active, true);
  assert.ok(rMid.transition > 0 && rMid.transition < 1, `transition=${rMid.transition} should ramp`);

  let rTp = rMid;
  for (let i = 0; i < 60; i++) {
    rTp = ctrl.update(0.03, { subjectPose, echoPose, baseCamera });
  }
  assert.equal(rTp.active, true);
  approx(rTp.transition, 1.0, 1e-6);
  approx(rTp.worldScale, 1.0, 1e-5);
  // Subject faces +Z, so camera eye must be behind at z < subject.z and above at y > target.y.
  assert.ok(rTp.eye[2] < subjectPose.head[2] - 1.5, `third_person eye.z=${rTp.eye[2]} should be behind subject`);
  assert.ok(rTp.eye[1] > rTp.target[1] + 0.3, `third_person eye.y=${rTp.eye[1]} should be above target`);
  approx(rTp.target[0], 0.5, 0.02, 'third_person target X follows subject');

  // 3. Dollhouse mode: shrinks worldScale to 0.25 (and respects setDollhouseScale clamping).
  ctrl.setMode('dollhouse');
  let rDh = null;
  for (let i = 0; i < 60; i++) {
    rDh = ctrl.update(0.03, { subjectPose, echoPose, baseCamera });
  }
  assert.equal(rDh.active, true);
  approx(rDh.worldScale, 0.25, 1e-3, 'dollhouse default scale 0.25');
  assert.ok(rDh.eye[1] > rDh.target[1] + 0.5, 'dollhouse looks down onto tabletop miniature');

  assert.equal(ctrl.setDollhouseScale(0.01), MIN_DOLLHOUSE_SCALE);
  assert.equal(ctrl.setDollhouseScale(5.0), MAX_DOLLHOUSE_SCALE);
  assert.equal(ctrl.setDollhouseScale(0.32), 0.32);
  for (let i = 0; i < 60; i++) {
    rDh = ctrl.update(0.03, { subjectPose, echoPose, baseCamera });
  }
  approx(rDh.worldScale, 0.32, 1e-3, 'dollhouse custom scale');

  // 4. Echo Eyes mode: places viewer at echo head pose looking back at live subject.
  ctrl.setMode('echo_eyes');
  let rEe = null;
  for (let i = 0; i < 60; i++) {
    rEe = ctrl.update(0.03, { subjectPose, echoPose, baseCamera });
  }
  assert.equal(rEe.active, true);
  approx(rEe.worldScale, 1.0, 1e-3);
  const eyeDistToEcho = v3Len(v3Sub(rEe.eye, echoPose.position));
  assert.ok(eyeDistToEcho < 0.15, `echo_eyes eye should sit at echo head (dist=${eyeDistToEcho})`);
  const lookDir = v3Norm(v3Sub(rEe.target, rEe.eye));
  const expectedDir = v3Norm(v3Sub([0.5, 1.5, -0.2], echoPose.position));
  assert.ok(v3Dot(lookDir, expectedDir) > 0.99, 'echo_eyes must look back at live body');

  // 5. Invalid mode rejected cleanly; returning to free settles active -> false.
  assert.equal(ctrl.setMode('invalid_mode'), false);
  assert.equal(ctrl.getMode(), 'echo_eyes');
  assert.equal(ctrl.setMode('free'), true);
  for (let i = 0; i < 60; i++) {
    rEe = ctrl.update(0.03, { subjectPose, echoPose, baseCamera });
  }
  assert.equal(rEe.active, false);
  approxVec(rEe.eye, baseCamera.eye, 1e-3, 'returned to free eye');
  approxVec(rEe.target, baseCamera.target, 1e-3, 'returned to free target');

  // 6. Malformed / missing inputs never produce NaN.
  ctrl.setMode('echo_eyes', { instant: true });
  const rFallback = ctrl.update(0.016, {
    subjectPose: { position: [NaN, 1, 0] },
    echoPose: null,
    baseCamera: { eye: [NaN, NaN, NaN], target: null },
  });
  for (let i = 0; i < 3; i++) {
    assert.ok(Number.isFinite(rFallback.eye[i]), `fallback eye[${i}] must be finite`);
    assert.ok(Number.isFinite(rFallback.target[i]), `fallback target[${i}] must be finite`);
  }
  assert.ok(Number.isFinite(rFallback.worldScale));
});

await test('extractPoseFromSkeleton and dampFactor pure helpers', () => {
  assert.equal(dampFactor(0, 10), 0);
  assert.equal(dampFactor(-1, 10), 0);
  assert.ok(dampFactor(0.1, 10) > 0.6 && dampFactor(0.1, 10) < 0.7);

  const joints = {
    0: [0.0, 1.70, 0.14, 0.95],  // nose
    3: [0.08, 1.70, 0.0, 0.90],  // L ear
    4: [-0.08, 1.70, 0.0, 0.90], // R ear
    5: [0.20, 1.42, 0.0, 0.95],  // L shoulder
    6: [-0.20, 1.42, 0.0, 0.95], // R shoulder
    11: [0.12, 0.96, 0.0, 0.95], // L hip
    12: [-0.12, 0.96, 0.0, 0.95],// R hip
  };
  const pose = extractPoseFromSkeleton(joints, m4Translate(1.0, 0.0, -2.0));
  assert.ok(pose);
  approx(pose.head[0], 1.0, 1e-4);
  approx(pose.head[1], 1.70, 1e-4);
  approx(pose.torso[0], 1.0, 1e-4);
  approx(pose.torso[1], 1.19, 1e-4);
  approxVec(pose.forward, [0, 0, 1], 1e-4);
});

await test('exported constants match spec bounds', () => {
  assert.equal(TIME_TRAIL_MIN_GHOSTS, 2);
  assert.equal(TIME_TRAIL_MAX_GHOSTS, 12);
  approx(TIME_TRAIL_DEFAULT_INTERVAL_SEC, 0.35, 1e-6);
  assert.deepEqual([...TIME_TRAIL_STYLES], ['hologram', 'marble', 'ghost']);
  assert.deepEqual([...PERSPECTIVE_MODES], ['free', 'third_person', 'dollhouse', 'echo_eyes']);
  assert.equal(MAX_ECHO_SLOTS, 4);
});

// ---------------------------------------------------------------------------
// Summary
// ---------------------------------------------------------------------------

console.log(`\nSummary: ${passed} passed, ${failed} failed`);
if (failed > 0) {
  process.exit(1);
}
