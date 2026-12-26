// Node v22 unit + static GLSL ES 3.00 lint + mock-WebGL2 integration tests for
// web/js/engine/renderers/* and web/js/engine/environment.js.

import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import * as math3d from '../web/js/engine/math3d.js';
import * as glUtils from '../web/js/engine/gl_utils.js';
import * as shaderCommon from '../web/js/engine/shader_common.js';
import * as frameGeom from '../web/js/engine/renderers/frame_geom.js';
import * as pointsMod from '../web/js/engine/renderers/points.js';
import * as meshMod from '../web/js/engine/renderers/mesh.js';
import * as splatsMod from '../web/js/engine/renderers/splats.js';
import * as voxelsMod from '../web/js/engine/renderers/voxels.js';
import * as persistMod from '../web/js/engine/renderers/persist.js';
import * as depthGpuMod from '../web/js/engine/renderers/depth_gpu.js';
import * as gapFillMod from '../web/js/engine/renderers/gap_fill.js';
import * as liveVolMod from '../web/js/engine/renderers/live_volume.js';
import * as colorHarmMod from '../web/js/engine/renderers/color_harmonize.js';
import * as skelWarpMod from '../web/js/engine/renderers/skeleton_warp.js';
import { ParticleField, SUBJECT_PARTICLE_DEFAULTS } from '../web/js/engine/particles.js';
import { SubjectLayer } from '../web/js/engine/renderers/subject_layer.js';
import {
  EnvironmentLayer,
  computeRigDeltaMatrix,
  reregisterPoints,
} from '../web/js/engine/environment.js';

const {
  unprojectFrameToCap,
  computeGridToColor,
  computeSensorTransforms,
  disposeCachedRendererPrograms,
  DEFAULT_RENDER_OPTIONS,
} = frameGeom;
const {
  buildBorderDistance,
  smoothDepthGrid,
  triangulateDepthGrid,
  triangulateXyzGrid,
  MeshCloudRenderer,
  TEX_STALE_MS,
} = meshMod;
const { computeSplatSizes } = splatsMod;
const { voxelizePoints, voxelizeBatches, createVoxelScratch } = voxelsMod;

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

function approx(a, b, eps = 1e-5, msg = '') {
  assert.ok(Math.abs(a - b) <= eps, `${msg} expected ${a} ~= ${b} (eps=${eps})`);
}

function approxVec(a, b, eps = 1e-5, msg = '') {
  assert.equal(a.length, b.length, `${msg} length mismatch`);
  for (let i = 0; i < a.length; i++) {
    approx(a[i], b[i], eps, `${msg}[${i}]`);
  }
}

function makePinholeXyTable(w, h, fx, fy, cx, cy) {
  const xy = new Float32Array(w * h * 4);
  for (let v = 0; v < h; v++) {
    for (let u = 0; u < w; u++) {
      const o = (v * w + u) * 4;
      xy[o] = (u - cx) / fx;
      xy[o + 1] = (v - cy) / fy;
      xy[o + 2] = 1.0;
      xy[o + 3] = 0.0;
    }
  }
  return { width: w, height: h, xy };
}

function makeRotYRowMajor(rad) {
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  return [c, 0, s, 0, 1, 0, -s, 0, c];
}

function makeRotXRowMajor(rad) {
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  return [1, 0, 0, 0, c, -s, 0, s, c];
}

// ---------------------------------------------------------------------------
// Minimal stateful mock WebGL2RenderingContext for lifecycle & state tests
// ---------------------------------------------------------------------------
function createMockGl({ allowFloatFbo = true, allowHalfFbo = true, maxTexSize = 4096 } = {}) {
  let nextId = 1;
  const enabled = new Set();
  const state = {
    fbo: null,
    viewport: new Int32Array([0, 0, 800, 600]),
    depthMask: true,
    depthFunc: 0x0201, // LESS
    cullMode: 0x0405,  // BACK
    frontFace: 0x0901, // CCW
    srcRgb: 1,
    dstRgb: 0,
    srcAlpha: 1,
    dstAlpha: 0,
    clearColor: new Float32Array([0, 0, 0, 1]),
    vao: null,
    activeTex: 0,
    boundTexByUnit: new Map(),
    fboAttachments: new Map(),
    progSamplers: new Map(),
    feedbackLoops: [],
    programsCreated: 0,
    texturesCreated: 0,
    texturesDeleted: 0,
    texImage2DCalls: [],
    texSubImage2DCalls: [],
    bufferSubDataCalls: 0,
    getParamCalls: 0,
    isEnabledCalls: 0,
    drawBuffersLog: [],
    draws: [],
    uniformLog: [],
    vertexAttribDefaults: [],
  };
  const livePrograms = new Set();
  const liveTextures = new Set();

  const gl = {
    VERTEX_SHADER: 0x8b31,
    FRAGMENT_SHADER: 0x8b30,
    COMPILE_STATUS: 0x8b81,
    LINK_STATUS: 0x8b82,
    ACTIVE_UNIFORMS: 0x8b86,
    ARRAY_BUFFER: 0x8892,
    ELEMENT_ARRAY_BUFFER: 0x8893,
    STATIC_DRAW: 0x88e4,
    DYNAMIC_DRAW: 0x88e8,
    TEXTURE_2D: 0x0de1,
    TEXTURE_3D: 0x806f,
    TEXTURE0: 0x84c0,
    TEXTURE1: 0x84c1,
    TEXTURE2: 0x84c2,
    TEXTURE3: 0x84c3,
    TEXTURE4: 0x84c4,
    TEXTURE5: 0x84c5,
    TEXTURE6: 0x84c6,
    TEXTURE7: 0x84c7,
    TEXTURE8: 0x84c8,
    TEXTURE9: 0x84c9,
    TEXTURE_MIN_FILTER: 0x2801,
    TEXTURE_MAG_FILTER: 0x2800,
    TEXTURE_WRAP_S: 0x2802,
    TEXTURE_WRAP_T: 0x2803,
    TEXTURE_WRAP_R: 0x8072,
    NEAREST: 0x2600,
    LINEAR: 0x2601,
    LINEAR_MIPMAP_LINEAR: 0x2703,
    REPEAT: 0x2901,
    CLAMP_TO_EDGE: 0x812f,
    UNPACK_ALIGNMENT: 0x0cf5,
    UNPACK_FLIP_Y_WEBGL: 0x9240,
    R16UI: 0x8234,
    RED_INTEGER: 0x8d94,
    RG: 0x8227,
    RG8: 0x822b,
    RG16F: 0x822f,
    RG32F: 0x8230,
    RGBA: 0x1908,
    RGBA8: 0x8058,
    RGBA16F: 0x881a,
    RGBA32F: 0x8814,
    FLOAT: 0x1406,
    HALF_FLOAT: 0x140b,
    UNSIGNED_BYTE: 0x1401,
    SHORT: 0x1402,
    UNSIGNED_SHORT: 0x1403,
    UNSIGNED_INT: 0x1405,
    FRAMEBUFFER: 0x8d40,
    FRAMEBUFFER_BINDING: 0x8ca6,
    COLOR_ATTACHMENT0: 0x8ce0,
    COLOR_ATTACHMENT1: 0x8ce1,
    DEPTH_ATTACHMENT: 0x8d00,
    DEPTH_COMPONENT: 0x1902,
    DEPTH_COMPONENT16: 0x81a5,
    DEPTH_COMPONENT24: 0x81a6,
    FRAMEBUFFER_COMPLETE: 0x8cd5,
    COLOR_BUFFER_BIT: 0x4000,
    DEPTH_BUFFER_BIT: 0x0100,
    COLOR_CLEAR_VALUE: 0x0c22,
    VIEWPORT: 0x0ba2,
    BLEND: 0x0be2,
    DEPTH_TEST: 0x0b71,
    SCISSOR_TEST: 0x0c11,
    CULL_FACE: 0x0b44,
    CULL_FACE_MODE: 0x0b45,
    FRONT_FACE: 0x0b46,
    BACK: 0x0405,
    CCW: 0x0901,
    DEPTH_WRITEMASK: 0x0b72,
    DEPTH_FUNC: 0x0b74,
    LESS: 0x0201,
    LEQUAL: 0x0203,
    ZERO: 0,
    ONE: 1,
    SRC_ALPHA: 0x0302,
    ONE_MINUS_SRC_ALPHA: 0x0303,
    DST_COLOR: 0x0306,
    BLEND_SRC_RGB: 0x80c9,
    BLEND_DST_RGB: 0x80c8,
    BLEND_SRC_ALPHA: 0x80cb,
    BLEND_DST_ALPHA: 0x80ca,
    ALIASED_POINT_SIZE_RANGE: 0x846d,
    MAX_TEXTURE_SIZE: 0x0d33,
    POINTS: 0,
    TRIANGLES: 4,

    _state: state,
    getExtension(name) {
      if (name === 'EXT_color_buffer_float') return allowFloatFbo ? {} : null;
      if (name === 'EXT_color_buffer_half_float') return allowHalfFbo ? {} : null;
      return null;
    },
    createShader(type) { return { id: nextId++, type, src: '', ok: true }; },
    shaderSource(sh, src) { sh.src = src; },
    compileShader(sh) { sh.ok = typeof sh.src === 'string' && sh.src.includes('#version 300 es') && sh.src.includes('void main'); },
    getShaderParameter(sh, pname) { return pname === gl.COMPILE_STATUS ? sh.ok : true; },
    getShaderInfoLog() { return ''; },
    deleteShader() {},
    createProgram() {
      const p = { id: nextId++, shaders: [], uniforms: [] };
      livePrograms.add(p);
      state.programsCreated++;
      return p;
    },
    isProgram(p) { return livePrograms.has(p); },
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
    getProgramParameter(p, pname) {
      if (pname === gl.LINK_STATUS) return true;
      if (pname === gl.ACTIVE_UNIFORMS) return p.uniforms.length;
      return 0;
    },
    getProgramInfoLog() { return ''; },
    getActiveUniform(p, i) { return p.uniforms[i]; },
    getUniformLocation(p, name) { return { prog: p.id, name }; },
    deleteProgram(p) { livePrograms.delete(p); },
    useProgram(p) { state.prog = p; },

    createBuffer() { return { id: nextId++ }; },
    bindBuffer() {},
    bufferData() {},
    bufferSubData() { state.bufferSubDataCalls++; },
    deleteBuffer() {},

    createVertexArray() { return { id: nextId++, enabled: new Set() }; },
    bindVertexArray(v) { state.vao = v; },
    deleteVertexArray() {},
    enableVertexAttribArray(loc) { if (state.vao) state.vao.enabled.add(loc); },
    disableVertexAttribArray(loc) { if (state.vao) state.vao.enabled.delete(loc); },
    vertexAttribPointer() {},
    vertexAttribDivisor() {},
    vertexAttrib1f(loc, x) { state.vertexAttribDefaults.push([loc, x]); },
    vertexAttrib2f(loc, x, y) { state.vertexAttribDefaults.push([loc, x, y]); },
    vertexAttrib3f(loc, x, y, z) { state.vertexAttribDefaults.push([loc, x, y, z]); },

    createTexture() {
      const t = { id: nextId++ };
      liveTextures.add(t);
      state.texturesCreated++;
      return t;
    },
    isTexture(t) { return liveTextures.has(t); },
    deleteTexture(t) {
      if (liveTextures.delete(t)) state.texturesDeleted++;
    },
    activeTexture(u) { state.activeTex = u - gl.TEXTURE0; },
    bindTexture(_t, tex) { state.boundTexByUnit.set(state.activeTex, tex); },
    texParameteri() {},
    pixelStorei() {},
    texImage2D(_t, _l, internalFormat, w, h, _b, format, type, data) {
      state.texImage2DCalls.push({ internalFormat, w, h, format, type, data });
    },
    texSubImage2D(_t, _l, x, y, w, h, format, type, src) {
      state.texSubImage2DCalls.push({ x, y, w, h, format, type, src });
    },
    texImage3D() {},

    createFramebuffer() { return { id: nextId++ }; },
    bindFramebuffer(_t, fbo) { state.fbo = fbo; },
    framebufferTexture2D(_t, att, _tt, tex) {
      if (!state.fbo) return;
      let m = state.fboAttachments.get(state.fbo);
      if (!m) { m = new Map(); state.fboAttachments.set(state.fbo, m); }
      m.set(att, tex);
    },
    framebufferTextureLayer(_t, att, tex) {
      if (!state.fbo) return;
      let m = state.fboAttachments.get(state.fbo);
      if (!m) { m = new Map(); state.fboAttachments.set(state.fbo, m); }
      m.set(att, tex);
    },
    drawBuffers(arr) { state.drawBuffersLog.push(Array.from(arr)); },
    checkFramebufferStatus() { return gl.FRAMEBUFFER_COMPLETE; },
    deleteFramebuffer() {},

    viewport(x, y, w, h) { state.viewport = new Int32Array([x, y, w, h]); },
    enable(cap) { enabled.add(cap); },
    disable(cap) { enabled.delete(cap); },
    isEnabled(cap) { state.isEnabledCalls++; return enabled.has(cap); },
    depthMask(v) { state.depthMask = Boolean(v); },
    depthFunc(f) { state.depthFunc = f; },
    cullFace(m) { state.cullMode = m; },
    frontFace(f) { state.frontFace = f; },
    blendFunc(s, d) { state.srcRgb = s; state.dstRgb = d; state.srcAlpha = s; state.dstAlpha = d; },
    blendFuncSeparate(sr, dr, sa, da) {
      state.srcRgb = sr; state.dstRgb = dr; state.srcAlpha = sa; state.dstAlpha = da;
    },
    clearColor(r, g, b, a) { state.clearColor = new Float32Array([r, g, b, a]); },
    clearDepth() {},
    colorMask() {},
    clear() {},

    getParameter(pname) {
      state.getParamCalls++;
      switch (pname) {
        case gl.FRAMEBUFFER_BINDING: return state.fbo;
        case gl.VIEWPORT: return new Int32Array(state.viewport);
        case gl.DEPTH_WRITEMASK: return state.depthMask;
        case gl.DEPTH_FUNC: return state.depthFunc;
        case gl.CULL_FACE_MODE: return state.cullMode;
        case gl.FRONT_FACE: return state.frontFace;
        case gl.BLEND_SRC_RGB: return state.srcRgb;
        case gl.BLEND_DST_RGB: return state.dstRgb;
        case gl.BLEND_SRC_ALPHA: return state.srcAlpha;
        case gl.BLEND_DST_ALPHA: return state.dstAlpha;
        case gl.COLOR_CLEAR_VALUE: return new Float32Array(state.clearColor);
        case gl.ALIASED_POINT_SIZE_RANGE: return new Float32Array([1, 256]);
        case gl.MAX_TEXTURE_SIZE: return maxTexSize;
        default: return 0;
      }
    },

    uniform1i(loc, v) {
      state.uniformLog.push([loc.name, v]);
      if (state.prog && /^u[A-Z]/.test(loc.name)) {
        let m = state.progSamplers.get(state.prog.id);
        if (!m) { m = new Map(); state.progSamplers.set(state.prog.id, m); }
        m.set(loc.name, v);
      }
    },
    uniform2i(loc, x, y) { state.uniformLog.push([loc.name, [x, y]]); },
    uniform3i(loc, x, y, z) { state.uniformLog.push([loc.name, [x, y, z]]); },
    uniform4i(loc, x, y, z, w) { state.uniformLog.push([loc.name, [x, y, z, w]]); },
    uniform1f(loc, v) { state.uniformLog.push([loc.name, v]); },
    uniform2f(loc, x, y) { state.uniformLog.push([loc.name, [x, y]]); },
    uniform3f(loc, x, y, z) { state.uniformLog.push([loc.name, [x, y, z]]); },
    uniform4f(loc, x, y, z, w) { state.uniformLog.push([loc.name, [x, y, z, w]]); },
    uniform1fv(loc, arr) { state.uniformLog.push([loc.name, Array.from(arr)]); },
    uniform2fv(loc, arr) { state.uniformLog.push([loc.name, Array.from(arr)]); },
    uniform3fv(loc, arr) { state.uniformLog.push([loc.name, Array.from(arr)]); },
    uniform4fv(loc, arr) { state.uniformLog.push([loc.name, Array.from(arr)]); },
    uniformMatrix3fv(loc, _tr, arr) { state.uniformLog.push([loc.name, Array.from(arr)]); },
    uniformMatrix4fv(loc, _tr, arr) { state.uniformLog.push([loc.name, Array.from(arr)]); },

    drawArrays(mode, first, count) {
      if (state.fbo && state.prog) {
        const atts = state.fboAttachments.get(state.fbo);
        const samplers = state.progSamplers.get(state.prog.id);
        if (atts && samplers) {
          const writeTexs = new Set(atts.values());
          for (const [uname, unit] of samplers.entries()) {
            const readTex = state.boundTexByUnit.get(unit);
            if (readTex && writeTexs.has(readTex)) {
              state.feedbackLoops.push({ progId: state.prog.id, uniform: uname, unit, texId: readTex.id });
            }
          }
        }
      }
      state.draws.push({ kind: 'arrays', mode, first, count, fbo: state.fbo, blend: enabled.has(gl.BLEND), depthMask: state.depthMask });
    },
    drawElements(mode, count, type, offset) {
      state.draws.push({ kind: 'elements', mode, count, type, offset, fbo: state.fbo, blend: enabled.has(gl.BLEND), depthMask: state.depthMask });
    },
    drawElementsInstanced(mode, count, type, offset, instances) {
      state.draws.push({ kind: 'instanced', mode, count, type, offset, instances, fbo: state.fbo, blend: enabled.has(gl.BLEND), depthMask: state.depthMask });
    },
  };
  return gl;
}

function makeRenderCtx(gl, overrides = {}) {
  const view = math3d.m4LookAt([0, 1.4, 3], [0, 0.9, 0], [0, 1, 0]);
  const proj = math3d.m4Perspective(Math.PI / 3, 800 / 600, 0.05, 50);
  return {
    gl,
    view,
    proj,
    viewProj: math3d.m4Mul(proj, view),
    camPos: [0, 1.4, 3],
    viewportW: 800,
    viewportH: 600,
    projScale: 600 * 0.5 * proj[5],
    dpr: 1,
    time: 1.2,
    dt: 1 / 60,
    captureMat: math3d.m4Identity(),
    directOutput: false,
    exposure: 1.0,
    lighting: shaderCommon.DEFAULT_LIGHTING,
    isReflection: false,
    isXr: false,
    isMobile: false,
    ...overrides,
  };
}

// ---------------------------------------------------------------------------
// 1. voxelizePoints & voxelizeBatches
// ---------------------------------------------------------------------------
await test('voxelizePoints: merge, snap to cell centers, mean sRGB color, null rgb', () => {
  const pos = new Float32Array([
    0.01, 0.02, 0.03,   // cell (0,0,0) -> (0.05, 0.05, 0.05)
    0.09, 0.08, 0.01,   // cell (0,0,0)
    -0.01, -0.02, 0.05, // cell (-1,-1,0) -> (-0.05, -0.05, 0.05)
  ]);
  const rgb = new Uint8Array([
    100, 50, 0,
    200, 151, 255,
    10, 20, 30,
  ]);
  const res = voxelizePoints(pos, rgb, 3, 0.1);
  assert.equal(res.count, 2);
  approxVec(Array.from(res.centers.subarray(0, 3)), [0.05, 0.05, 0.05]);
  approxVec(Array.from(res.centers.subarray(3, 6)), [-0.05, -0.05, 0.05]);
  assert.deepEqual(Array.from(res.rgb.subarray(0, 3)), [150, 101, 128]);
  assert.deepEqual(Array.from(res.rgb.subarray(3, 6)), [10, 20, 30]);

  const noCol = voxelizePoints(pos, null, 3, 0.1, res.scratch);
  assert.equal(noCol.count, 2);
  assert.deepEqual(Array.from(noCol.rgb), [255, 255, 255, 255, 255, 255]);
});

await test('voxelizePoints: determinism across order, epoch reuse, epoch wrap, count=0', () => {
  const scratch = createVoxelScratch(16, 1024);
  const posA = new Float32Array([0.01, 0, 0, 0.02, 0, 0, 0.25, 0, 0]);
  const rgbA = new Uint8Array([10, 20, 30, 50, 60, 70, 200, 100, 50]);
  const posB = new Float32Array([0.25, 0, 0, 0.02, 0, 0, 0.01, 0, 0]);
  const rgbB = new Uint8Array([200, 100, 50, 50, 60, 70, 10, 20, 30]);

  const toMap = (r) => {
    const m = new Map();
    for (let i = 0; i < r.count; i++) {
      const k = `${r.centers[i * 3].toFixed(4)},${r.centers[i * 3 + 1].toFixed(4)},${r.centers[i * 3 + 2].toFixed(4)}`;
      m.set(k, [r.rgb[i * 3], r.rgb[i * 3 + 1], r.rgb[i * 3 + 2]]);
    }
    return m;
  };

  const mA = toMap(voxelizePoints(posA, rgbA, 3, 0.1, scratch));
  const mB = toMap(voxelizePoints(posB, rgbB, 3, 0.1, scratch));
  assert.deepEqual(mA, mB);

  // Reuse with completely different single point: no stale cells from earlier epoch.
  const r2 = voxelizePoints(new Float32Array([0.55, 0.55, 0.55]), new Uint8Array([1, 2, 3]), 1, 0.1, scratch);
  assert.equal(r2.count, 1);
  assert.deepEqual(Array.from(r2.rgb), [1, 2, 3]);

  // Force uint32 epoch wrap-around.
  scratch.epoch = 0xffffffff;
  const r3 = voxelizePoints(new Float32Array([0.01, 0, 0]), new Uint8Array([9, 8, 7]), 1, 0.1, scratch);
  assert.equal(scratch.epoch, 1);
  assert.equal(r3.count, 1);
  assert.deepEqual(Array.from(r3.rgb), [9, 8, 7]);

  // count = 0 and invalid voxelSize.
  assert.equal(voxelizePoints(posA, rgbA, 0, 0.1, scratch).count, 0);
  assert.equal(voxelizePoints(posA, rgbA, 3, 0, scratch).count, 0);
  assert.equal(voxelizePoints(posA, rgbA, 3, NaN, scratch).count, 0);
});

await test('voxelizePoints: dynamic growth, hard cap, large-coord & NaN/Inf safety', () => {
  // Large coords beyond old +-32768 limit must not collide; huge/NaN/Inf must not loop.
  const pos = new Float32Array([
    0, 0, 0,
    655.36, 0, 0,       // ix = 65536 at 0.01m (would alias in 16-bit packing)
    1e6, -1e6, 5e5,     // ix = 1e8, valid in Int32
    1e20, 0, 0,         // out of range -> skipped
    NaN, 0, 0,          // skipped
    0, Infinity, -Infinity, // skipped
  ]);
  const r = voxelizePoints(pos, null, 6, 0.01);
  assert.equal(r.count, 3);

  // Growth + cap without infinite loop.
  const n = 200;
  const many = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) many[i * 3] = i * 0.1;
  const capped = createVoxelScratch(16, 64);
  const rc = voxelizePoints(many, null, n, 0.05, capped);
  assert.equal(rc.count, 64);
  assert.equal(capped.cap, 64);

  const grown = createVoxelScratch(16, 1024);
  const rg = voxelizePoints(many, null, n, 0.05, grown);
  assert.equal(rg.count, 200);
  assert.ok(grown.cap >= 200);

  // Multi-sensor batch merge averages RGB, sensorSrgb, depthM, and ir16.
  const bm = voxelizeBatches([
    {
      positions: new Float32Array([0.01, 0.01, 0.01]),
      rgb: new Uint8Array([100, 0, 0]),
      count: 1,
      sensorSrgb: [0, 200, 255],
      depthM: new Float32Array([1.0]),
      ir16: new Uint16Array([1000]),
    },
    {
      positions: new Float32Array([0.02, 0.02, 0.02]),
      rgb: new Uint8Array([200, 100, 0]),
      count: 1,
      sensorSrgb: [200, 100, 5],
      depthM: new Float32Array([3.0]),
      ir16: new Uint16Array([3000]),
    },
  ], 0.1);
  assert.equal(bm.count, 1);
  assert.equal(bm.hasIr16, true);
  assert.deepEqual(Array.from(bm.rgb), [150, 50, 0]);
  assert.deepEqual(Array.from(bm.sensorRgb), [100, 150, 130]);
  approx(bm.meta[0], 2.0);
  approx(bm.meta[1], 2000);
});

// ---------------------------------------------------------------------------
// 2. buildBorderDistance
// ---------------------------------------------------------------------------
await test('buildBorderDistance: boundary=0, interior grows, depth cut creates boundary, oversized cellMap safe', () => {
  const W = 5, H = 5, count = W * H;
  const indices = new Uint32Array(count);
  // Oversized cellMap with sentinel garbage past W*H to ensure strict bounds check.
  const cellMap = new Int32Array(W * H + 20).fill(-1);
  for (let i = 0; i < count; i++) {
    indices[i] = i;
    cellMap[i] = i;
  }
  for (let i = count; i < cellMap.length; i++) cellMap[i] = 0;

  const out = buildBorderDistance({ count, indices, cellMap, gridW: W, gridH: H, isCut: () => false });
  assert.equal(out[0], 0);
  assert.equal(out[1 * W + 1], 1);
  assert.equal(out[2 * W + 2], 2);
  assert.equal(out[3 * W + 2], 1);
  assert.equal(out[4 * W + 4], 0);

  // Depth cut splitting cols 0..2 (1000mm) from cols 3..4 (2000mm).
  const depth = new Float32Array(count);
  for (let v = 0; v < H; v++) {
    for (let u = 0; u < W; u++) depth[v * W + u] = u <= 2 ? 1000 : 2000;
  }
  const cutOut = buildBorderDistance({
    count,
    indices,
    cellMap,
    gridW: W,
    gridH: H,
    isCut: (i, j) => Math.abs(depth[i] - depth[j]) > 80,
  });
  // (2, 2) touches (3, 2) across the cut -> 0; (1, 2) is 1 ring inside.
  assert.equal(cutOut[2 * W + 2], 0);
  assert.equal(cutOut[2 * W + 3], 0);
  assert.equal(cutOut[2 * W + 1], 1);
});

// ---------------------------------------------------------------------------
// 3. triangulateDepthGrid & smoothDepthGrid
// ---------------------------------------------------------------------------
await test('triangulateDepthGrid: quad -> 2 tris, missing top-left, maxEdge cut, skipFlying, count=0, clean cellMap', () => {
  const scratch = {};
  const W = 4, H = 4;
  // Single 2x2 quad at (1,1), (2,1), (1,2), (2,2).
  const idx = new Uint32Array([1 * W + 1, 1 * W + 2, 2 * W + 1, 2 * W + 2]);
  const flat = new Uint16Array([1500, 1500, 1500, 1500]);
  const r1 = triangulateDepthGrid({ depthMm: flat, count: 4, indices: idx, gridW: W, gridH: H, maxEdgeMm: 80, scratch });
  assert.equal(r1.triCount, 2);
  assert.equal(r1.indexCount, 6);
  assert.ok(scratch.cellMap.every((v) => v === -1), 'cellMap must have no stale entries');

  // One corner jumps by 500mm: shorter-diagonal split keeps the 1 valid triangle, cuts the other.
  const step = new Uint16Array([1500, 2000, 1500, 1500]);
  const r2 = triangulateDepthGrid({ depthMm: step, count: 4, indices: idx, gridW: W, gridH: H, maxEdgeMm: 80, scratch });
  assert.equal(r2.triCount, 1);
  assert.ok(!Array.from(r2.indices).includes(1), 'discontinuous vertex 1 must be excluded');
  assert.ok(scratch.cellMap.every((v) => v === -1));

  // Two-column split (left 1500, right 2000) -> 0 triangles.
  const split = new Uint16Array([1500, 2000, 1500, 2000]);
  const r3 = triangulateDepthGrid({ depthMm: split, count: 4, indices: idx, gridW: W, gridH: H, maxEdgeMm: 80, scratch });
  assert.equal(r3.triCount, 0);
  assert.ok(scratch.cellMap.every((v) => v === -1));

  // skipFlying on top-left corner (vertex 0) -> missing-top-left fallback emits 1 triangle (1,2,3).
  const flags = new Uint8Array([1, 0, 0, 0]);
  const r4 = triangulateDepthGrid({
    depthMm: flat, count: 4, indices: idx, gridW: W, gridH: H, maxEdgeMm: 80,
    flags, skipFlying: true, scratch,
  });
  assert.equal(r4.triCount, 1);
  assert.deepEqual(Array.from(r4.indices), [1, 2, 3]);
  assert.ok(scratch.cellMap.every((v) => v === -1));

  // Without skipFlying, all 4 vertices connect -> 2 triangles.
  const r5 = triangulateDepthGrid({
    depthMm: flat, count: 4, indices: idx, gridW: W, gridH: H, maxEdgeMm: 80,
    flags, skipFlying: false, scratch,
  });
  assert.equal(r5.triCount, 2);

  // count = 0.
  const r0 = triangulateDepthGrid({ depthMm: flat, count: 0, indices: idx, gridW: W, gridH: H, maxEdgeMm: 80, scratch });
  assert.equal(r0.triCount, 0);
  assert.equal(r0.indexCount, 0);

  // XYZ triangulation sanity.
  const pos = new Float32Array([0, 0, -1, 0.02, 0, -1, 0, -0.02, -1, 0.02, -0.02, -1]);
  const rx = triangulateXyzGrid({ positions: pos, count: 4, indices: idx, gridW: W, gridH: H, maxEdge: 0.05, scratch });
  assert.equal(rx.triCount, 2);
  assert.ok(scratch.cellMap.every((v) => v === -1));
});

await test('smoothDepthGrid: flattens small jitter, preserves step edge, clears cellMap', () => {
  const W = 4, H = 3, count = W * H;
  const indices = new Uint32Array(count);
  const depth = new Uint16Array(count);
  for (let v = 0; v < H; v++) {
    for (let u = 0; u < W; u++) {
      const i = v * W + u;
      indices[i] = i;
      depth[i] = u < 2 ? 1000 : 2000;
    }
  }
  // Add a 20mm bump on (1, 1) (inside the 1000mm side, adjacent to 2000mm step).
  depth[1 * W + 1] = 1020;
  const scratch = {};
  const sm = smoothDepthGrid({
    depthMm: depth, count, indices, gridW: W, gridH: H,
    maxEdgeMm: 80, iterations: 1, lambda: 0.5, scratch,
  });
  // (1,1) has 3 valid neighbors at 1000mm and 1 cut neighbor at 2000mm -> 1020 + 0.5*(1000-1020) = 1010.
  approx(sm[1 * W + 1], 1010, 1e-4);
  // Right side of step edge must be completely untouched at 2000mm.
  approx(sm[1 * W + 2], 2000, 1e-4);
  approx(sm[1 * W + 3], 2000, 1e-4);
  assert.ok(scratch.cellMap.every((v) => v === -1));

  // count = 0.
  assert.equal(smoothDepthGrid({ depthMm: depth, count: 0, indices, gridW: W, gridH: H }).length, 0);
});

// ---------------------------------------------------------------------------
// 4. computeSplatSizes
// ---------------------------------------------------------------------------
await test('computeSplatSizes: matches grid spacing, does not balloon across maxEdge cut, handles count=0', () => {
  const W = 4, H = 2, count = W * H;
  const fx = 500, fy = 500, cx = 2, cy = 1;
  const xyTable = makePinholeXyTable(W, H, fx, fy, cx, cy);
  const calib = { depth: { w: W, h: H, fx, fy, cx, cy, dist: [0, 0, 0, 0, 0, 0, 0, 0] }, xyTable };
  const indices = new Uint32Array(count);
  const depthMm = new Uint16Array(count);
  for (let v = 0; v < H; v++) {
    for (let u = 0; u < W; u++) {
      const i = v * W + u;
      indices[i] = i;
      depthMm[i] = u < 2 ? 2000 : 3000; // 1.0 m step between col 1 and col 2
    }
  }
  const scratch = {};
  const sizes = computeSplatSizes({
    kind: 'depth', count, indices, gridW: W, gridH: H,
    maxEdge: 0.08, depthMm, calib, scratch,
  });
  // At z=2m, fx=500 -> spacing = 2/500 = 0.004 m; at z=3m -> 0.006 m.
  approx(sizes[0], 0.004, 1e-5, 'fg interior');
  approx(sizes[1], 0.004, 1e-5, 'fg silhouette must not balloon');
  approx(sizes[2], 0.006, 1e-5, 'bg silhouette must not balloon');
  approx(sizes[3], 0.006, 1e-5, 'bg interior');
  assert.ok(scratch.cellMap.every((v) => v === -1));

  // Fallback without xyTable (step/fx) with stepU=2.
  const sizesNoXy = computeSplatSizes({
    kind: 'depth', count, indices, gridW: W, gridH: H,
    maxEdge: 0.08, depthMm, calib: { depth: calib.depth }, stepU: 2, stepV: 2, scratch,
  });
  approx(sizesNoXy[1], 0.008, 1e-5);
  approx(sizesNoXy[2], 0.012, 1e-5);

  // Flying pixel skipped -> size 0.
  const flags = new Uint8Array(count);
  flags[0] = 1;
  const sizesFly = computeSplatSizes({
    kind: 'depth', count, indices, gridW: W, gridH: H,
    maxEdge: 0.08, depthMm, calib, flags, skipFlying: true, scratch,
  });
  assert.equal(sizesFly[0], 0);
  approx(sizesFly[1], 0.004, 1e-5);

  // XYZ path + count=0.
  const pos = new Float32Array([0, 0, -2, 0.01, 0, -2, 0.02, 0, -3]);
  const sXyz = computeSplatSizes({
    kind: 'xyz', count: 3, indices: new Uint32Array([0, 1, 2]), gridW: 3, gridH: 1,
    maxEdge: 0.08, positions: pos, scratch,
  });
  approx(sXyz[0], 0.01, 1e-5);
  approx(sXyz[1], 0.01, 1e-5);
  approx(sXyz[2], 0.01, 1e-5); // isolated after cut -> frame mean
  assert.equal(computeSplatSizes({ kind: 'depth', count: 0, indices, gridW: W, gridH: H }).length, 0);
});

// ---------------------------------------------------------------------------
// 5. unprojectFrameToCap, computeGridToColor & reregisterPoints
// ---------------------------------------------------------------------------
await test('unprojectFrameToCap: extrinsic, rig, stepU/stepV, skipFlying, invalid LUT, compact grid', () => {
  const xyTable = makePinholeXyTable(8, 8, 10, 10, 4, 4);
  // Mark (0, 0) invalid.
  xyTable.xy[2] = 0;

  const extrinsic = { R: makeRotXRowMajor(0.2), t: [0.03, -0.01, 0.02] };
  const rig = { R: makeRotYRowMajor(Math.PI / 2), t: [1.5, 1.2, -0.4] };
  const calib = {
    sensorId: 0,
    key: 'k0',
    depth: { w: 8, h: 8, fx: 10, fy: 10, cx: 4, cy: 4, dist: [0, 0, 0, 0, 0, 0, 0, 0] },
    extrinsic,
    rig,
    color: {
      w: 16, h: 16, fx: 12, fy: 12, cx: 8, cy: 8, dist: [0, 0, 0, 0, 0, 0, 0, 0],
      R: makeRotYRowMajor(-0.1), t: [-0.032, 0.0, 0.002],
    },
    xyTable,
  };

  const frame = {
    kind: 'depth',
    magic: 'CPV3',
    sensorId: 0,
    frameId: 7,
    count: 3,
    gridW: 4,
    gridH: 4,
    stepU: 2,
    stepV: 2,
    u: new Uint16Array([0, 3, 2]), // (0,0) invalid LUT; (3,1) -> full (6,2); (2,2) flying
    v: new Uint16Array([0, 1, 2]),
    indices: null,
    depthMm: new Uint16Array([1000, 2000, 1500]),
    noiseDeltaMm: null,
    ir16: null,
    rgb: new Uint8Array([1, 2, 3, 40, 50, 60, 7, 8, 9]),
    flags: new Uint8Array([0, 0, 1]),
    normals: null,
    isDemo: false,
    frameKey: 7,
  };

  const out = unprojectFrameToCap(frame, calib, { skipFlying: true, includeGrid: true });
  assert.equal(out.count, 1);
  assert.deepEqual(Array.from(out.rgb), [40, 50, 60]);
  assert.deepEqual(Array.from(out.grid.indices), [1 * 4 + 3]);

  // Manual chain: p_grid_opt -> extrinsic -> F -> rig.
  const rx = (6 - 4) / 10; // 0.2
  const ry = (2 - 4) / 10; // -0.2
  const z = 2.0;
  const pGrid = [rx * z, ry * z, z];
  const pDepth = math3d.m4TransformPoint(math3d.m4FromRtRowMajor(extrinsic.R, extrinsic.t), pGrid);
  const pView = [pDepth[0], -pDepth[1], -pDepth[2]];
  const pCap = math3d.m4TransformPoint(math3d.m4FromRtRowMajor(rig.R, rig.t), pView);
  approxVec(Array.from(out.positions), pCap, 1e-5);

  // Verify computeGridToColor == M_d2c * M_g2d.
  const g2c = computeGridToColor(calib);
  const pColExpected = math3d.m4TransformPoint(math3d.m4FromRtRowMajor(calib.color.R, calib.color.t), pDepth);
  const pColActual = [
    g2c.R[0] * pGrid[0] + g2c.R[3] * pGrid[1] + g2c.R[6] * pGrid[2] + g2c.t[0],
    g2c.R[1] * pGrid[0] + g2c.R[4] * pGrid[1] + g2c.R[7] * pGrid[2] + g2c.t[1],
    g2c.R[2] * pGrid[0] + g2c.R[5] * pGrid[1] + g2c.R[8] * pGrid[2] + g2c.t[2],
  ];
  approxVec(pColActual, pColExpected, 1e-5);

  // Verify sensorFwd matches R_rig * (0, 0, -1).
  const tf = computeSensorTransforms(calib, null);
  const expectedFwd = math3d.m4TransformDir(math3d.m4FromRtRowMajor(rig.R, rig.t), [0, 0, -1]);
  approxVec(tf.sensorFwd, expectedFwd, 1e-5);
});

await test('reregisterPoints: identity -> calibrated -> recalibrated -> reset to null (drift-free)', () => {
  const pView = new Float32Array([0.3, -0.2, -1.8, -0.5, 0.4, -2.5]);
  const rig1 = { R: makeRotYRowMajor(0.7), t: [1.0, 0.5, -0.3] };
  const rig2 = { R: makeRotYRowMajor(-1.1), t: [-0.8, 1.4, 2.0] };

  // Captured uncalibrated (null) -> calibrated (rig1).
  const p1 = reregisterPoints(pView, 2, null, rig1);
  const m1 = math3d.m4FromRtRowMajor(rig1.R, rig1.t);
  approxVec(Array.from(p1.subarray(0, 3)), math3d.m4TransformPoint(m1, [0.3, -0.2, -1.8]), 1e-5);

  // Captured under rig1 -> recalibrated to rig2.
  const p2 = reregisterPoints(p1, 2, rig1, rig2);
  const m2 = math3d.m4FromRtRowMajor(rig2.R, rig2.t);
  approxVec(Array.from(p2.subarray(0, 3)), math3d.m4TransformPoint(m2, [0.3, -0.2, -1.8]), 1e-5);
  approxVec(Array.from(p2.subarray(3, 6)), math3d.m4TransformPoint(m2, [-0.5, 0.4, -2.5]), 1e-5);

  // Reset from rig2 back to null -> recovers original pView.
  const p0 = reregisterPoints(p2, 2, rig2, null);
  approxVec(Array.from(p0), Array.from(pView), 1e-5);

  // Delta matrix of (rig1, rig1) is identity.
  approxVec(Array.from(computeRigDeltaMatrix(rig1, rig1)), Array.from(math3d.m4Identity()), 1e-6);

  // Nested 3x3 R also works.
  const rig1Nested = {
    R: [rig1.R.slice(0, 3), rig1.R.slice(3, 6), rig1.R.slice(6, 9)],
    t: rig1.t,
  };
  approxVec(Array.from(reregisterPoints(pView, 2, null, rig1Nested)), Array.from(p1), 1e-5);
});

// ---------------------------------------------------------------------------
// 6. Static GLSL ES 3.00 lint across shader_common.js and renderers/*.js
// ---------------------------------------------------------------------------
function stripGlslComments(src) {
  return src.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/[^\n]*/g, '');
}

function checkBalanced(src, label) {
  const pairs = [['{', '}'], ['(', ')'], ['[', ']']];
  for (const [open, close] of pairs) {
    let depth = 0;
    for (let i = 0; i < src.length; i++) {
      const ch = src[i];
      if (ch === open) depth++;
      else if (ch === close) {
        depth--;
        assert.ok(depth >= 0, `${label}: unmatched '${close}' at offset ${i}`);
      }
    }
    assert.equal(depth, 0, `${label}: unbalanced '${open}'/'${close}' (depth=${depth})`);
  }
}

function checkNoArrayFuncParams(clean, label) {
  // Match function signatures (returnType name(params) { or ;)
  const fnRe = /\b(?:void|bool|int|uint|float|vec[234]|ivec[234]|uvec[234]|bvec[234]|mat[234])\s+\w+\s*\(([^)]*)\)\s*\{/g;
  let m;
  while ((m = fnRe.exec(clean)) !== null) {
    const params = m[1];
    assert.ok(!/\[[^\]]*\]/.test(params), `${label}: fixed-size array function param in "${m[0]}"`);
  }
}

function extractTopLevelDecls(clean, qualifier) {
  // Only inspect brace-depth 0 lines so local `out` function params are ignored.
  let depth = 0;
  let top = '';
  for (let i = 0; i < clean.length; i++) {
    const ch = clean[i];
    if (ch === '{' || ch === '(') depth++;
    else if (ch === '}' || ch === ')') depth--;
    else if (depth === 0) top += ch;
  }
  const re = new RegExp(`(?:layout\\s*\\s*)?\\b${qualifier}\\s+(?:(?:highp|mediump|lowp|flat|smooth)\\s+)*(\\w+)\\s+(\\w+)(\\s*\\[[^\\]]+\\])?\\s*;`, 'g');
  const map = new Map();
  let m;
  while ((m = re.exec(top)) !== null) {
    const key = m[2];
    const type = `${m[1]}${m[3] ? m[3].replace(/\s+/g, '') : ''}`;
    assert.ok(!map.has(key), `Duplicate ${qualifier} '${key}'`);
    map.set(key, type);
  }
  return map;
}

await test('GLSL ES 3.00 static lint: all shaders and snippets', () => {
  const fullShaders = [
    ['FULLSCREEN_VS', shaderCommon.FULLSCREEN_VS, 'vs'],
    ['POINT_VS', pointsMod.POINT_VS, 'vs'],
    ['POINT_FS', pointsMod.POINT_FS, 'fs'],
    ['MESH_VS', meshMod.MESH_VS, 'vs'],
    ['MESH_FS', meshMod.MESH_FS, 'fs'],
    ['SPLAT_VS', splatsMod.SPLAT_VS, 'vs'],
    ['SPLAT_FS', splatsMod.SPLAT_FS, 'fs'],
    ['VOXEL_VS', voxelsMod.VOXEL_VS, 'vs'],
    ['VOXEL_FS', voxelsMod.VOXEL_FS, 'fs'],
    ['PERSIST_SCATTER_VS', persistMod.PERSIST_SCATTER_VS, 'vs'],
    ['PERSIST_SCATTER_FS', persistMod.PERSIST_SCATTER_FS, 'fs'],
    ['PERSIST_POS_FS', persistMod.PERSIST_POS_FS, 'fs'],
    ['PERSIST_COL_FS', persistMod.PERSIST_COL_FS, 'fs'],
    ['PERSIST_RENDER_VS', persistMod.PERSIST_RENDER_VS, 'vs'],
    ['PERSIST_RENDER_FS', persistMod.PERSIST_RENDER_FS, 'fs'],
  ];

  const snippets = [
    ['HEADER', shaderCommon.HEADER],
    ['COMMON_MATH', shaderCommon.COMMON_MATH],
    ['AGX_GLSL', shaderCommon.AGX_GLSL],
    ['DIRECT_OUT_GLSL', shaderCommon.DIRECT_OUT_GLSL],
    ['COLOR_MODE_GLSL', shaderCommon.COLOR_MODE_GLSL],
    ['LIGHTING_GLSL', shaderCommon.LIGHTING_GLSL],
    ['UNPROJECT_UNIFORMS', shaderCommon.UNPROJECT_UNIFORMS],
    ['COLOR_UV_GLSL', shaderCommon.COLOR_UV_GLSL],
    ['SURFACE_COLOR_GLSL', frameGeom.SURFACE_COLOR_GLSL],
  ];

  const glsl100Re = /\b(attribute|varying|gl_FragColor|gl_FragData|texture2D|textureCube)\b/;

  for (const [name, src] of snippets) {
    assert.equal(typeof src, 'string', `${name} must be a string`);
    const clean = stripGlslComments(src);
    checkBalanced(clean, name);
    assert.ok(!glsl100Re.test(clean), `${name}: contains GLSL100 keyword`);
    checkNoArrayFuncParams(clean, name);
    const agxMatches = clean.match(/\bconst\s+mat3\s+AGX_INSET\b/g) || [];
    assert.ok(agxMatches.length <= 1, `${name}: duplicate AGX_INSET`);
  }

  for (const [name, src, stage] of fullShaders) {
    assert.equal(typeof src, 'string', `${name} must be a string`);
    assert.ok(src.startsWith('#version 300 es\n'), `${name}: must start with '#version 300 es'`);
    const clean = stripGlslComments(src);
    assert.ok(clean.includes('precision highp float;'), `${name}: missing highp float`);
    assert.ok(clean.includes('precision highp int;'), `${name}: missing highp int`);
    assert.ok(clean.includes('precision highp sampler2D;'), `${name}: missing highp sampler2D`);
    assert.ok(/\bvoid\s+main\s*\(\s*\)/.test(clean), `${name}: missing void main()`);
    checkBalanced(clean, name);
    assert.ok(!glsl100Re.test(clean), `${name}: contains GLSL100 keyword: ${clean.match(glsl100Re)?.[0]}`);
    checkNoArrayFuncParams(clean, name);

    const agxMatches = clean.match(/\bconst\s+mat3\s+AGX_INSET\b/g) || [];
    assert.ok(agxMatches.length <= 1, `${name}: duplicate AGX_INSET (${agxMatches.length})`);

    // Duplicate function definition check.
    const fnNames = new Set();
    const fnRe = /\b(?:void|bool|int|uint|float|vec[234]|ivec[234]|mat[234])\s+(\w+)\s*\([^)]*\)\s*\{/g;
    let fm;
    while ((fm = fnRe.exec(clean)) !== null) {
      assert.ok(!fnNames.has(fm[1]), `${name}: duplicate function ${fm[1]}`);
      fnNames.add(fm[1]);
    }

    const uniforms = extractTopLevelDecls(clean, 'uniform');
    if (stage === 'vs') {
      let samplers = 0;
      for (const t of uniforms.values()) {
        if (t.includes('sampler')) samplers++;
      }
      assert.ok(samplers <= 2, `${name}: VS sampler count ${samplers} > 2`);
      const outs = extractTopLevelDecls(clean, 'out');
      assert.ok(outs.size <= 6, `${name}: VS out varying count ${outs.size} > 6`);
    } else {
      const outs = extractTopLevelDecls(clean, 'out');
      assert.ok(outs.has('fragColor'), `${name}: FS missing out fragColor`);
    }
  }

  // Verify paired VS/FS varyings and shared uniform types match.
  const pairs = [
    ['point', pointsMod.POINT_VS, pointsMod.POINT_FS],
    ['mesh', meshMod.MESH_VS, meshMod.MESH_FS],
    ['splat', splatsMod.SPLAT_VS, splatsMod.SPLAT_FS],
    ['voxel', voxelsMod.VOXEL_VS, voxelsMod.VOXEL_FS],
    ['persist_scatter', persistMod.PERSIST_SCATTER_VS, persistMod.PERSIST_SCATTER_FS],
    ['persist_pos', shaderCommon.FULLSCREEN_VS, persistMod.PERSIST_POS_FS],
    ['persist_col', shaderCommon.FULLSCREEN_VS, persistMod.PERSIST_COL_FS],
    ['persist_render', persistMod.PERSIST_RENDER_VS, persistMod.PERSIST_RENDER_FS],
  ];
  for (const [label, vs, fsSrc] of pairs) {
    const vc = stripGlslComments(vs);
    const fc = stripGlslComments(fsSrc);
    const vOuts = extractTopLevelDecls(vc, 'out');
    const fIns = extractTopLevelDecls(fc, 'in');
    for (const [k, t] of fIns) {
      assert.equal(vOuts.get(k), t, `${label}: FS in '${k}' (${t}) does not match VS out (${vOuts.get(k)})`);
    }
    const vUni = extractTopLevelDecls(vc, 'uniform');
    const fUni = extractTopLevelDecls(fc, 'uniform');
    for (const [k, t] of fUni) {
      if (vUni.has(k)) {
        assert.equal(vUni.get(k), t, `${label}: shared uniform '${k}' type mismatch`);
      }
    }
  }

  // Ensure no Unicode em-dashes or ../../protocol/ imports in any file we created.
  const scopedFiles = [
    'web/js/engine/renderers/frame_geom.js',
    'web/js/engine/renderers/points.js',
    'web/js/engine/renderers/mesh.js',
    'web/js/engine/renderers/splats.js',
    'web/js/engine/renderers/voxels.js',
    'web/js/engine/renderers/persist.js',
    'web/js/engine/renderers/subject_layer.js',
    'web/js/engine/environment.js',
  ];
  for (const rel of scopedFiles) {
    const txt = fs.readFileSync(path.join(REPO_ROOT, rel), 'utf8');
    assert.ok(!txt.includes('\u2014'), `${rel}: contains Unicode em-dash`);
    assert.ok(!/from\s+['"][^'"]*protocol\//.test(txt), `${rel}: imports from protocol/`);
  }
});

// ---------------------------------------------------------------------------
// 7. SubjectLayer & EnvironmentLayer mock-WebGL2 lifecycle, fallbacks & state
// ---------------------------------------------------------------------------
await test('SubjectLayer: all 5 modes, stash before calib, CPV3->CPV2->CPV3, count=0, fallbacks, GL state restore, program sharing', () => {
  const gl = createMockGl();
  const ctx = makeRenderCtx(gl);
  const layer = new SubjectLayer(gl, { id: 'live', enableFusion: true, enableBeams: true });
  const layer2 = new SubjectLayer(gl, { id: 'playback', enableFusion: false, enableBeams: false });

  const xyTable = makePinholeXyTable(4, 4, 50, 50, 2, 2);
  const calib0 = {
    sensorId: 0, key: 'c0',
    depth: { w: 4, h: 4, fx: 50, fy: 50, cx: 2, cy: 2, dist: [0, 0, 0, 0, 0, 0, 0, 0] },
    extrinsic: null,
    rig: { R: makeRotYRowMajor(0.2), t: [-1, 1.2, 1.5] },
    color: { w: 8, h: 8, fx: 60, fy: 60, cx: 4, cy: 4, dist: [0, 0, 0, 0, 0, 0, 0, 0], R: [1,0,0,0,1,0,0,0,1], t: [0.03,0,0] },
    xyTable,
  };
  const calib1 = { ...calib0, sensorId: 1, key: 'c1', rig: { R: makeRotYRowMajor(-0.2), t: [1, 1.2, 1.5] } };

  const mkDepth = (sid, key, count = 4) => ({
    kind: 'depth', magic: 'CPV3', sensorId: sid, frameId: key, count,
    gridW: 4, gridH: 4, stepU: 1, stepV: 1,
    u: new Uint16Array([1, 2, 1, 2]),
    v: new Uint16Array([1, 1, 2, 2]),
    indices: new Uint32Array([5, 6, 9, 10]),
    depthMm: new Uint16Array([1500, 1500, 1500, 1500]),
    noiseDeltaMm: null, ir16: null, flags: null, normals: null,
    rgb: new Uint8Array(12).fill(180),
    gravity: null, texture: null, uv: null, isDemo: false, frameKey: key,
  });

  // 1. Stash depth frame before calib arrives.
  layer.setFrame(0, mkDepth(0, 1));
  assert.equal(layer.getStatus().totalPoints, 0);
  layer.renderOpaque(ctx, { ...DEFAULT_RENDER_OPTIONS, renderMode: 'points' });
  assert.equal(gl._state.draws.length, 0);

  // Calib arrives -> stashed frame promotes and renders.
  layer.setSensorCalib(0, calib0);
  assert.equal(layer.getStatus().totalPoints, 4);
  layer.setFrame(1, mkDepth(1, 1), calib1);
  assert.equal(layer.getStatus().totalPoints, 8);
  assert.deepEqual(layer.getSensorIds(), [0, 1]);
  assert.equal(layer.getBeamSources().length, 2);
  assert.equal(layer2.getBeamSources().length, 0);

  // 2. Render all 5 modes and verify GL state is always restored cleanly.
  gl.enable(gl.DEPTH_TEST);
  gl.depthMask(true);
  gl.disable(gl.BLEND);
  gl.disable(gl.CULL_FACE);
  const fakeXrFbo = { id: 9999 };
  gl.bindFramebuffer(gl.FRAMEBUFFER, fakeXrFbo);

  for (const mode of ['points', 'mesh', 'splats', 'voxels', 'persist']) {
    gl._state.draws.length = 0;
    const opts = {
      ...DEFAULT_RENDER_OPTIONS,
      renderMode: mode,
      colorMode: 'rgb',
      fusionEnabled: true,
      persistBlend: 'normal',
    };
    layer.tick(1 / 60, opts, ctx.captureMat);
    layer.renderReflection(ctx, opts);
    layer.renderOpaque(ctx, opts);
    layer.renderTransparent(ctx, opts);
    assert.equal(layer.getStatus().activeMode, mode);
    assert.equal(layer.getStatus().fallbackReason, null);
    assert.ok(gl._state.draws.length > 0, `${mode} should issue draw calls`);
    assert.equal(gl._state.fbo, fakeXrFbo, `${mode} must restore bound FBO`);
    assert.equal(gl._state.depthMask, true, `${mode} must restore depthMask`);
    assert.equal(gl.isEnabled(gl.BLEND), false, `${mode} must restore BLEND`);
    assert.equal(gl.isEnabled(gl.CULL_FACE), false, `${mode} must restore CULL_FACE`);
    if (mode === 'mesh') {
      // 2 sensors * (pass A + fusion pass B) = 4 drawElements calls.
      assert.equal(gl._state.draws.filter((d) => d.kind === 'elements').length, 4);
    }
    if (mode === 'voxels') {
      // Merged into ONE instanced draw call when shellSeparation === 0.
      assert.equal(gl._state.draws.filter((d) => d.kind === 'instanced').length, 1);
    }
  }

  // Voxels with shellSeparation > 0 draws per-sensor (2 instanced calls).
  gl._state.draws.length = 0;
  layer.renderOpaque(ctx, { ...DEFAULT_RENDER_OPTIONS, renderMode: 'voxels', shellSeparation: 0.2 });
  assert.equal(gl._state.draws.filter((d) => d.kind === 'instanced').length, 2);

  // Persist additive & multiply draw in renderTransparent only.
  for (const pb of ['additive', 'multiply']) {
    gl._state.draws.length = 0;
    const opts = { ...DEFAULT_RENDER_OPTIONS, renderMode: 'persist', persistBlend: pb };
    layer.renderOpaque(ctx, opts);
    assert.equal(gl._state.draws.length, 0);
    layer.renderTransparent(ctx, opts);
    assert.equal(gl._state.draws.length, 2);
    assert.equal(gl._state.depthMask, true);
    assert.equal(gl.isEnabled(gl.BLEND), false);
  }

  // cloudAsParticles draws in renderTransparent only.
  gl._state.draws.length = 0;
  const partOpts = {
    ...DEFAULT_RENDER_OPTIONS, renderMode: 'points', cloudAsParticles: true,
    repellers: [[0, 1, 0]], repelRadius: 0.2, repelStrength: 0.16,
  };
  layer.renderOpaque(ctx, partOpts);
  assert.equal(gl._state.draws.length, 0);
  layer.renderTransparent(ctx, partOpts);
  assert.equal(gl._state.draws.length, 2);

  // Program sharing across SubjectLayer instances.
  const progsBefore = gl._state.programsCreated;
  layer2.setFrame(0, mkDepth(0, 1), calib0);
  layer2.renderOpaque(ctx, { ...DEFAULT_RENDER_OPTIONS, renderMode: 'points' });
  layer2.renderOpaque(ctx, { ...DEFAULT_RENDER_OPTIONS, renderMode: 'mesh' });
  assert.equal(gl._state.programsCreated, progsBefore, 'second SubjectLayer must reuse cached programs');

  // 3. Mid-stream CPV3 -> CPV2 (no grid) -> CPV3 switch + fallback to points.
  const xyzNoGrid = {
    kind: 'xyz', magic: 'CPV2', sensorId: 0, frameId: 2, count: 3,
    positions: new Float32Array([0, 1, 0, 0.02, 1, 0, 0, 1.02, 0]),
    rgb: null, gravity: null, grid: null, uv: null, texture: null, isDemo: false, frameKey: 2,
  };
  layer.setSensorVisible(1, false);
  layer.setFrame(0, xyzNoGrid);
  for (const mode of ['mesh', 'splats', 'persist']) {
    layer.renderOpaque(ctx, { ...DEFAULT_RENDER_OPTIONS, renderMode: mode });
    const st = layer.getStatus();
    assert.equal(st.activeMode, 'points', `${mode} without grid must fall back to points`);
    assert.ok(st.fallbackReason && st.fallbackReason.length > 0);
  }
  layer.setFrame(0, mkDepth(0, 3));
  layer.renderOpaque(ctx, { ...DEFAULT_RENDER_OPTIONS, renderMode: 'mesh' });
  assert.equal(layer.getStatus().activeMode, 'mesh');

  // 4. count = 0 clears drawn geometry (no frozen ghost).
  layer.setFrame(0, mkDepth(0, 4, 0));
  for (const mode of ['points', 'mesh', 'splats', 'voxels']) {
    gl._state.draws.length = 0;
    layer.renderOpaque(ctx, { ...DEFAULT_RENDER_OPTIONS, renderMode: mode });
    layer.renderTransparent(ctx, { ...DEFAULT_RENDER_OPTIONS, renderMode: mode });
    assert.equal(gl._state.draws.length, 0, `${mode} must draw 0 when count=0`);
  }

  // 5. sampleWorldPoints (stratified, deterministic, respects captureMat).
  layer.setSensorVisible(1, true);
  layer.setFrame(0, mkDepth(0, 5));
  const sampled = layer.sampleWorldPoints(4, math3d.m4Translate(0, 1, 0));
  assert.equal(sampled.count, 4);
  assert.equal(sampled.rgb.length, 12);

  // 6. setSensorRig does not re-upload xyTable.
  const texBefore = gl._state.texturesCreated;
  layer.setSensorRig(0, { R: makeRotYRowMajor(0.5), t: [0, 1, 2] });
  assert.equal(gl._state.texturesCreated, texBefore);

  // 7. Persist fallback when float FBO is unsupported.
  const glNoFloat = createMockGl({ allowFloatFbo: false, allowHalfFbo: false });
  const lNoFloat = new SubjectLayer(glNoFloat);
  lNoFloat.setFrame(0, mkDepth(0, 1), calib0);
  lNoFloat.tick(1 / 60, { ...DEFAULT_RENDER_OPTIONS, renderMode: 'persist' });
  assert.equal(lNoFloat.getStatus().activeMode, 'points');
  assert.ok(lNoFloat.getStatus().fallbackReason.includes('Float render targets'));
  lNoFloat.dispose();

  // 8. MeshCloudRenderer stale texture & epoch-guarded clearTexture.
  const mr = new MeshCloudRenderer(gl);
  mr._tex = gl.createTexture();
  mr._hasTex = true;
  mr._texLastArrivalMs = 100;
  mr._texLastDecodeMs = 110;
  mr._lastGeomFrameMs = 100; // paused on same frame -> keep texture
  mr.checkTextureStale(110 + TEX_STALE_MS + 500);
  assert.equal(mr.hasFreshTexture(), true);
  mr._lastGeomFrameMs = 200; // newer textureless frame arrived -> expire after TEX_STALE_MS
  mr.checkTextureStale(110 + TEX_STALE_MS + 10);
  assert.equal(mr.hasFreshTexture(), false);
  const ep = mr._texEpoch;
  mr.clearTexture();
  assert.equal(mr._texEpoch, ep + 1);
  mr.dispose();

  layer.dispose();
  layer2.dispose();
  disposeCachedRendererPrograms(gl);
});

await test('EnvironmentLayer: snapshot, re-register on updateRigPoses, mesh fallback, getPoints, clear', () => {
  const gl = createMockGl();
  const ctx = makeRenderCtx(gl);
  const env = new EnvironmentLayer(gl);
  assert.equal(env.hasContent(), false);
  assert.equal(env.hasMesh(), false);

  const rig1 = { R: makeRotYRowMajor(Math.PI / 2), t: [1, 0, 0] };
  const f0 = {
    kind: 'xyz', magic: 'CPV1', sensorId: 0, frameId: 1, count: 4,
    positions: new Float32Array([0, 0, -1, 0.02, 0, -1, 0, -0.02, -1, 0.02, -0.02, -1]),
    rgb: new Uint8Array(12).fill(120),
    grid: { width: 2, height: 2, indices: new Uint32Array([0, 1, 2, 3]) },
    uv: null, texture: null, isDemo: false, frameKey: 1,
  };
  env.setSnapshots([{ sensorId: 0, frame: f0, calib: null, rigAtCapture: null }], { meshMaxEdge: 0.08, meshSmoothing: 0 });
  assert.equal(env.hasContent(), true);
  assert.equal(env.hasMesh(), true);
  assert.equal(env.getPointCount(), 4);

  // Re-register to rig1: (0, 0, -1) rotated +90 deg around Y is (-1, 0, 0), + (1, 0, 0) = (0, 0, 0).
  env.updateRigPoses({ 0: rig1 });
  approxVec(Array.from(env.getPoints().positions.subarray(0, 3)), [0, 0, 0], 1e-5);

  // Reset to null -> back to (0, 0, -1).
  env.updateRigPoses(null);
  approxVec(Array.from(env.getPoints().positions.subarray(0, 3)), [0, 0, -1], 1e-5);

  // Render mesh and points (including cloudAsParticles).
  gl._state.draws.length = 0;
  env.renderOpaque(ctx, { visible: true, renderMode: 'mesh' });
  assert.equal(gl._state.draws.length, 1);
  assert.equal(gl._state.draws[0].kind, 'elements');

  gl._state.draws.length = 0;
  env.renderOpaque(ctx, { visible: true, renderMode: 'points', cloudAsParticles: true });
  assert.equal(gl._state.draws.length, 0);
  env.renderTransparent(ctx, { visible: true, renderMode: 'points', cloudAsParticles: true });
  assert.equal(gl._state.draws.length, 1);

  // Snapshot without grid -> mesh mode falls back to points.
  env.setSnapshots([{ sensorId: 0, frame: { ...f0, grid: null }, calib: null, rigAtCapture: null }]);
  assert.equal(env.hasMesh(), false);
  gl._state.draws.length = 0;
  env.renderOpaque(ctx, { visible: true, renderMode: 'mesh' });
  assert.equal(gl._state.draws[0].kind, 'arrays');

  env.clear();
  assert.equal(env.hasContent(), false);
  assert.equal(env.getPointCount(), 0);
  env.dispose();
  disposeCachedRendererPrograms(gl);
});

await test('Phase 1: RG32F xyTable packing (50% VRAM), SubjectLayer stereo prep cache & zero GL readbacks, Mesh atomic texture + texSubImage2D', async () => {
  const gl = createMockGl();

  // 1. RG32F xyTable packing & upload.
  const rawXy = new Float32Array([
    0.125, -0.25, 1.0, 0.0,  // valid
    0.5, 0.5, 0.0, 0.0,      // invalid (valid flag = 0)
    NaN, 0.1, 1.0, 0.0,      // invalid (NaN)
    -0.3, 0.4, 1.0, 0.0,     // valid
  ]);
  const xyTable = { width: 2, height: 2, xy: rawXy };
  const rg = glUtils.packXyTableRg32f(xyTable);
  assert.equal(rg.length, 2 * 2 * 2, 'RG32F table must be 2 floats/pixel (50% of RGBA32F)');
  approx(rg[0], 0.125, 1e-6);
  approx(rg[1], -0.25, 1e-6);
  assert.equal(rg[2], glUtils.XY_INVALID_SENTINEL);
  assert.equal(rg[3], glUtils.XY_INVALID_SENTINEL);
  assert.equal(rg[4], glUtils.XY_INVALID_SENTINEL);
  assert.equal(rg[5], glUtils.XY_INVALID_SENTINEL);
  approx(rg[6], -0.3, 1e-6);
  approx(rg[7], 0.4, 1e-6);

  // Cached on xyTable._rg32f.
  assert.equal(glUtils.packXyTableRg32f(xyTable), rg);

  gl._state.texImage2DCalls.length = 0;
  const uploaded = glUtils.uploadXyTableTexture(gl, xyTable);
  assert.equal(uploaded.format, 'RG32F');
  assert.equal(gl._state.texImage2DCalls.length, 1);
  assert.equal(gl._state.texImage2DCalls[0].internalFormat, gl.RG32F);
  assert.equal(gl._state.texImage2DCalls[0].format, gl.RG);

  // 2. SubjectLayer stereo prep caching + zero GL readbacks during render passes.
  const ctx = makeRenderCtx(gl);
  const layer = new SubjectLayer(gl);
  const calib0 = {
    sensorId: 0, key: 'c0',
    depth: { w: 4, h: 4, fx: 20, fy: 20, cx: 2, cy: 2 },
    extrinsic: { R: [1, 0, 0, 0, 1, 0, 0, 0, 1], t: [0, 0, 0] },
    rig: { R: [1, 0, 0, 0, 1, 0, 0, 0, 1], t: [0, 1, 0] },
    xyTable: makePinholeXyTable(4, 4, 20, 20, 2, 2),
  };
  const frame0 = {
    kind: 'depth', magic: 'CPV3', sensorId: 0, frameId: 1, count: 4,
    u: new Uint16Array([0, 1, 0, 1]),
    v: new Uint16Array([0, 0, 1, 1]),
    depthMm: new Uint16Array([1000, 1000, 1000, 1000]),
    rgb: new Uint8Array(12).fill(180),
    grid: { width: 4, height: 4, indices: new Uint32Array([0, 1, 4, 5]) },
    stepU: 1, stepV: 1, uv: null, texture: null, isDemo: false, frameKey: 1,
  };
  layer.setSensorCalib(0, calib0);
  layer.setFrame(0, frame0, calib0);

  let prepCalls = 0;
  const origPrep = layer._preparePass.bind(layer);
  layer._preparePass = (...args) => { prepCalls++; return origPrep(...args); };

  const meshOpts = { ...DEFAULT_RENDER_OPTIONS, renderMode: 'mesh' };
  // Warm up programs + tick once.
  layer.tick(1 / 60, meshOpts, math3d.m4Identity());
  assert.equal(prepCalls, 1, 'tick() prepares once');

  // Stereo left + right eyes (opaque + transparent + reflection) must hit cache (0 extra _preparePass calls).
  // Also assert 0 synchronous gl.getParameter / gl.isEnabled calls during draw passes.
  layer.renderOpaque(ctx, meshOpts); // first draw warms up shader program cache
  gl._state.getParamCalls = 0;
  gl._state.isEnabledCalls = 0;
  layer.renderOpaque(ctx, meshOpts);
  layer.renderTransparent(ctx, meshOpts);
  layer.renderReflection({ ...ctx, isReflection: true }, meshOpts);
  layer.renderOpaque(ctx, meshOpts); // second stereo eye
  layer.renderTransparent(ctx, meshOpts);
  assert.equal(prepCalls, 1, 'all passes across stereo eyes must reuse cached _preparePass result');
  assert.equal(gl._state.getParamCalls, 0, 'zero synchronous gl.getParameter readbacks during render');
  assert.equal(gl._state.isEnabledCalls, 0, 'zero synchronous gl.isEnabled readbacks during render');

  // 3. MeshCloudRenderer atomic texture commit + fixed-size 64px texSubImage2D reuse.
  const pendingDecodes = [];
  const mr = new MeshCloudRenderer(gl);
  mr.setJpegDecoder((bytes) => new Promise((resolve) => {
    pendingDecodes.push({ bytes, resolve });
  }));

  const mkTexFrame = (fid, crop) => ({
    kind: 'xyz', magic: 'CPV1', sensorId: 0, frameId: fid, count: 4,
    positions: new Float32Array([0, 1, 0, 0.02, 1, 0, 0, 1.02, 0, 0.02, 1.02, 0]),
    rgb: new Uint8Array(12).fill(200),
    grid: { width: 2, height: 2, indices: new Uint32Array([0, 1, 2, 3]) },
    uv: new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]),
    texture: { data: new Uint8Array([0xff, 0xd8, fid, 0xff, 0xd9]), crop },
    isDemo: false, frameKey: fid,
  });

  // Frame 1 arrives with texture: decode is pending (first frame renders geometry right away).
  mr.uploadFrame(mkTexFrame(1, [0, 0, 1, 1]), null, { allowTexture: true, syncKey: 'f1', frameToken: 1 });
  assert.equal(pendingDecodes.length, 1);
  assert.equal(mr.hasFreshTexture(), false, 'texture must not be marked ready before decode completes');

  // Resolve decode #1 (bitmap 200x150 -> allocates 256x192 RGBA8 texture + texSubImage2D).
  gl._state.texImage2DCalls.length = 0;
  gl._state.texSubImage2DCalls.length = 0;
  let closed1 = false;
  pendingDecodes[0].resolve({ width: 200, height: 150, close() { closed1 = true; } });
  await new Promise((r) => setImmediate(r));
  assert.equal(mr.commitReadyAtomic(), true, 'commitReadyAtomic must commit decoded frame + bitmap together');
  assert.equal(mr.hasFreshTexture(), true);
  assert.equal(closed1, true, 'ImageBitmap must be closed immediately after GPU upload');
  assert.equal(gl._state.texImage2DCalls.length, 1);
  assert.equal(gl._state.texImage2DCalls[0].w, 256, 'allocated width rounded up to 64px bucket');
  assert.equal(gl._state.texImage2DCalls[0].h, 192, 'allocated height rounded up to 64px bucket');
  assert.equal(gl._state.texSubImage2DCalls.length, 1);
  approx(mr._texContentW / mr._texAllocW, 200 / 256, 1e-6);

  // Frame 2 arrives with slightly different crop (220x160, still fits in 256x192 bucket!):
  // While decode #2 is pending, geometry holds frame 1 (_syncKey === 'f1') with zero desync.
  mr.uploadFrame(mkTexFrame(2, [0.1, 0.1, 0.9, 0.9]), null, { allowTexture: true, syncKey: 'f2', frameToken: 2 });
  assert.equal(pendingDecodes.length, 2);
  assert.equal(mr._syncKey, 'f1', 'geometry must stay on frame 1 until frame 2 JPEG decode finishes');
  let closed2 = false;
  pendingDecodes[1].resolve({ width: 220, height: 160, close() { closed2 = true; } });
  await new Promise((r) => setImmediate(r));
  assert.equal(mr.commitReadyAtomic(), true);
  assert.equal(mr._syncKey, 'f2', 'frame 2 geometry and texture commit atomically together');
  assert.equal(closed2, true);
  assert.equal(gl._state.texImage2DCalls.length, 1, 'no texImage2D reallocation when crop stays within 64px bucket');
  assert.equal(gl._state.texSubImage2DCalls.length, 2, 'second frame updates in-place via texSubImage2D');

  mr.dispose();
  layer.dispose();
  disposeCachedRendererPrograms(gl);
});

await test('Phase 1 regression: SubjectLayer + MeshCloudRenderer consecutive CTEX atomic commits, pool wraparound immunity, paused slider rebuild, decode error fallback', async () => {
  const gl = createMockGl();
  const ctx = makeRenderCtx(gl);
  const layer = new SubjectLayer(gl);
  const pendingDecodes = [];
  layer.setJpegDecoder((bytes, crop) => new Promise((resolve, reject) => {
    pendingDecodes.push({ bytes, crop, resolve, reject });
  }));

  const calib0 = {
    sensorId: 0, key: 'c0',
    depth: { w: 4, h: 4, fx: 20, fy: 20, cx: 2, cy: 2 },
    extrinsic: { R: [1, 0, 0, 0, 1, 0, 0, 0, 1], t: [0, 0, 0] },
    rig: { R: [1, 0, 0, 0, 1, 0, 0, 0, 1], t: [0, 1, 0] },
    xyTable: makePinholeXyTable(4, 4, 20, 20, 2, 2),
  };
  layer.setSensorCalib(0, calib0);

  // Build CPV3 depth frames with varying quad count (2 tris vs 8 tris) so triCount changes visibly.
  const mkDepthCtex = (fid, dense, crop, withTex = true) => {
    const coords = dense
      ? [[0,0],[1,0],[2,0],[0,1],[1,1],[2,1],[0,2],[1,2],[2,2]] // 3x3 -> 8 tris
      : [[0,0],[1,0],[0,1],[1,1]];                              // 2x2 -> 2 tris
    const n = coords.length;
    const u = new Uint16Array(n);
    const v = new Uint16Array(n);
    const indices = new Uint32Array(n);
    const depthMm = new Uint16Array(n);
    for (let i = 0; i < n; i++) {
      u[i] = coords[i][0];
      v[i] = coords[i][1];
      indices[i] = v[i] * 4 + u[i];
      depthMm[i] = 1000;
    }
    return {
      kind: 'depth', magic: 'CPV3', sensorId: 0, frameId: fid, count: n,
      gridW: 4, gridH: 4, stepU: 1, stepV: 1,
      u, v, indices, depthMm,
      rgb: new Uint8Array(n * 3).fill(180),
      uv: null,
      texture: withTex ? { data: new Uint8Array([0xff, 0xd8, fid, 0xff, 0xd9]), crop } : null,
      isDemo: false, frameKey: fid,
    };
  };

  const meshOpts = { ...DEFAULT_RENDER_OPTIONS, renderMode: 'mesh', meshTextureEnabled: true, colorMode: 'rgb' };

  // Frame 1: pre-CTEX (no texture). Establishes initial mesh (2 tris).
  layer.setFrame(0, mkDepthCtex(1, false, null, false));
  layer.tick(1 / 60, meshOpts, math3d.m4Identity());
  layer.renderOpaque(ctx, meshOpts);
  const mesh = layer._sensors.get(0).mesh;
  assert.ok(mesh, 'mesh renderer created');
  assert.equal(mesh.triCount, 2);
  const syncKey1 = mesh._syncKey;
  assert.equal(mesh.hasFreshTexture(), false);

  // Frame 2: CTEX arrives (dense 3x3 -> 8 tris, crop A).
  // Must enqueue atomic decode via tick() -> uploadFrame(), NOT prematurely via setFrame().
  const frame2 = mkDepthCtex(2, true, [0.1, 0.1, 0.9, 0.9], true);
  layer.setFrame(0, frame2);
  assert.equal(pendingDecodes.length, 0, 'setFrame must not bypass atomic enqueue with non-atomic applyTexture');
  layer.tick(1 / 60, meshOpts, math3d.m4Identity());
  layer.renderOpaque(ctx, meshOpts);
  assert.equal(pendingDecodes.length, 1, 'tick() enqueues atomic JPEG decode');
  assert.equal(mesh._syncKey, syncKey1, 'while decode #1 is pending, geometry holds frame 1');
  assert.equal(mesh.triCount, 2);

  // Simulate CpvScratchPool ring wraparound clobbering frame2's source arrays while decode is in flight!
  frame2.depthMm.fill(0);
  frame2.u.fill(0);
  frame2.v.fill(0);
  frame2.indices.fill(0);

  // Resolve decode #1 -> next tick commits BOTH texture AND dense 8-tri geometry atomically!
  gl._state.texSubImage2DCalls.length = 0;
  pendingDecodes[0].resolve({ width: 200, height: 150, close() {} });
  await new Promise((r) => setImmediate(r));
  layer.tick(1 / 60, meshOpts, math3d.m4Identity());
  layer.renderOpaque(ctx, meshOpts);
  assert.equal(gl._state.texSubImage2DCalls.length, 1);
  assert.equal(mesh.hasFreshTexture(), true);
  assert.notEqual(mesh._syncKey, syncKey1, 'mesh._syncKey must advance atomically with texture');
  assert.equal(mesh.triCount, 8, 'snapshotted frame2 geometry must survive source TypedArray overwrite');
  assert.deepEqual(mesh._texCrop, [0.1, 0.1, 0.9, 0.9]);
  const syncKey2 = mesh._syncKey;

  // Frame 3: second consecutive CTEX frame (sparse 2x2 -> 2 tris, crop B).
  layer.setFrame(0, mkDepthCtex(3, false, [0.2, 0.2, 0.8, 0.8], true));
  layer.tick(1 / 60, meshOpts, math3d.m4Identity());
  assert.equal(pendingDecodes.length, 2);
  assert.equal(mesh._syncKey, syncKey2, 'geometry holds frame 2 until decode #2 finishes');
  pendingDecodes[1].resolve({ width: 220, height: 160, close() {} });
  await new Promise((r) => setImmediate(r));
  layer.tick(1 / 60, meshOpts, math3d.m4Identity());
  layer.renderOpaque(ctx, meshOpts);
  assert.equal(gl._state.texSubImage2DCalls.length, 2);
  assert.notEqual(mesh._syncKey, syncKey2, 'frame 3 syncKey must advance');
  assert.equal(mesh.triCount, 2, 'frame 3 geometry must update alongside texSubImage2D');
  assert.deepEqual(mesh._texCrop, [0.2, 0.2, 0.8, 0.8]);
  const syncKey3 = mesh._syncKey;

  // Paused on frame 3: tweaking meshMaxEdge must immediately rebuild geometry (never frozen).
  const tweakedOpts = { ...meshOpts, meshMaxEdge: 0.12 };
  layer.tick(1 / 60, tweakedOpts, math3d.m4Identity());
  assert.notEqual(mesh._syncKey, syncKey3, 'slider change while paused on textured frame must rebuild mesh');

  // Frame 4: corrupt/rejected JPEG decode must NOT freeze geometry on subsequent tick.
  layer.setFrame(0, mkDepthCtex(4, true, [0.05, 0.05, 0.95, 0.95], true));
  layer.tick(1 / 60, tweakedOpts, math3d.m4Identity());
  assert.equal(pendingDecodes.length, 3);
  pendingDecodes[2].reject(new Error('corrupt jpeg'));
  await new Promise((r) => setImmediate(r));
  layer.tick(1 / 60, tweakedOpts, math3d.m4Identity());
  assert.equal(mesh.triCount, 8, 'failed JPEG decode must fall back to uploading geometry cleanly');

  layer.dispose();
  disposeCachedRendererPrograms(gl);
});

await test('Phase 2: depth_gpu.js GLSL ES 3.00 lint, zero protocol/ imports, GPU Points/Mesh(static quad IBO)/Splats, temporal interp & GPU Particle MRT scatter', () => {
  // 1. Static GLSL ES 3.00 lint + VS/FS matching for all 10 depth_gpu.js shaders.
  const gpuShaders = [
    ['DEPTH_FILTER_FS', depthGpuMod.DEPTH_FILTER_FS, 'fs', false],
    ['DEPTH_NORMAL_FS', depthGpuMod.DEPTH_NORMAL_FS, 'fs', false],
    ['GPU_POINTS_VS', depthGpuMod.GPU_POINTS_VS, 'vs', false],
    ['GPU_POINTS_FS', depthGpuMod.GPU_POINTS_FS, 'fs', false],
    ['GPU_MESH_VS', depthGpuMod.GPU_MESH_VS, 'vs', false],
    ['GPU_MESH_FS', depthGpuMod.GPU_MESH_FS, 'fs', false],
    ['GPU_SPLAT_VS', depthGpuMod.GPU_SPLAT_VS, 'vs', false],
    ['GPU_SPLAT_FS', depthGpuMod.GPU_SPLAT_FS, 'fs', false],
    ['GPU_PARTICLE_SCATTER_VS', depthGpuMod.GPU_PARTICLE_SCATTER_VS, 'vs', false],
    ['GPU_PARTICLE_SCATTER_FS', depthGpuMod.GPU_PARTICLE_SCATTER_FS, 'fs', true],
  ];
  const glsl100Re = /\b(attribute|varying|gl_FragColor|gl_FragData|texture2D|textureCube)\b/;
  for (const [name, src, stage, isMrt] of gpuShaders) {
    assert.ok(src.startsWith('#version 300 es\n'), `${name}: must start with #version 300 es`);
    const clean = stripGlslComments(src);
    checkBalanced(clean, name);
    assert.ok(!glsl100Re.test(clean), `${name}: contains GLSL100 keyword`);
    checkNoArrayFuncParams(clean, name);
    assert.ok(/\bvoid\s+main\s*\(\s*\)/.test(clean), `${name}: missing void main()`);
    const uniforms = extractTopLevelDecls(clean, 'uniform');
    if (stage === 'vs') {
      let samplers = 0;
      for (const t of uniforms.values()) if (t.includes('sampler')) samplers++;
      assert.ok(samplers <= 16, `${name}: VS sampler count ${samplers} > 16`);
      const outs = extractTopLevelDecls(clean, 'out');
      assert.ok(outs.size <= 6, `${name}: VS varying count ${outs.size} > 6`);
    } else if (!isMrt) {
      const outs = extractTopLevelDecls(clean, 'out');
      assert.ok(outs.has('fragColor'), `${name}: FS missing out fragColor`);
    }
  }

  const gpuPairs = [
    ['gpu_filter', shaderCommon.FULLSCREEN_VS, depthGpuMod.DEPTH_FILTER_FS],
    ['gpu_normal', shaderCommon.FULLSCREEN_VS, depthGpuMod.DEPTH_NORMAL_FS],
    ['gpu_points', depthGpuMod.GPU_POINTS_VS, depthGpuMod.GPU_POINTS_FS],
    ['gpu_mesh', depthGpuMod.GPU_MESH_VS, depthGpuMod.GPU_MESH_FS],
    ['gpu_splats', depthGpuMod.GPU_SPLAT_VS, depthGpuMod.GPU_SPLAT_FS],
    ['gpu_scatter', depthGpuMod.GPU_PARTICLE_SCATTER_VS, depthGpuMod.GPU_PARTICLE_SCATTER_FS],
  ];
  for (const [label, vs, fsSrc] of gpuPairs) {
    const vOuts = extractTopLevelDecls(stripGlslComments(vs), 'out');
    const fIns = extractTopLevelDecls(stripGlslComments(fsSrc), 'in');
    for (const [k, t] of fIns) {
      assert.equal(vOuts.get(k), t, `${label}: varying '${k}' mismatch (${vOuts.get(k)} vs ${t})`);
    }
  }

  // Zero protocol/ imports and zero Unicode em-dashes in depth_gpu.js.
  const dgSrc = fs.readFileSync(path.join(REPO_ROOT, 'web/js/engine/renderers/depth_gpu.js'), 'utf8');
  assert.ok(!dgSrc.includes('protocol/'), 'depth_gpu.js must not import from protocol/');
  assert.ok(!dgSrc.includes('\u2014'), 'depth_gpu.js must not contain Unicode em-dashes');

  // 2. End-to-end CPV4 GPU pipeline in SubjectLayer (Points, Mesh static quad IBO, Splats, Particle MRT scatter).
  const gl = createMockGl();
  const ctx = makeRenderCtx(gl);
  const layer = new SubjectLayer(gl);
  const calib0 = {
    sensorId: 0, key: 'c0',
    depth: { w: 16, h: 16, fx: 20, fy: 20, cx: 8, cy: 8 },
    extrinsic: { R: [1, 0, 0, 0, 1, 0, 0, 0, 1], t: [0, 0, 0] },
    rig: { R: [1, 0, 0, 0, 1, 0, 0, 0, 1], t: [0, 1, 0] },
    xyTable: makePinholeXyTable(16, 16, 20, 20, 8, 8),
  };
  layer.setSensorCalib(0, calib0);

  const mkCpv4Frame = (fid, zVal) => {
    const grid = new Uint16Array(16 * 16);
    for (let y = 4; y < 12; y++) {
      for (let x = 4; x < 12; x++) grid[y * 16 + x] = zVal;
    }
    return {
      kind: 'depth', magic: 'CPV4', sensorId: 0, frameId: fid, count: 64,
      gridW: 16, gridH: 16, stepU: 1, stepV: 1,
      depthGrid: grid, activeRect: [4, 4, 8, 8],
      colorCrop: [4, 4, 8, 8],
      colorBitmap: { width: 8, height: 8, close() {} },
      colorJpeg: null, colorIrGray: false,
      u: null, v: null, indices: null, depthMm: null, rgb: null,
      texture: null, uv: null, isDemo: false, frameKey: `cpv4:${fid}`,
    };
  };

  // Frame 1 + Frame 2 + Frame 3: verify ZERO WebGL2 texture feedback loops
  // (read texture bound to uPrevState !== write FBO color attachment on frame 1!).
  gl._state.feedbackLoops.length = 0;
  layer.setFrame(0, mkCpv4Frame(1, 1500));
  layer.tick(1 / 60, { ...DEFAULT_RENDER_OPTIONS, renderMode: 'mesh' }, math3d.m4Identity());
  assert.equal(gl._state.feedbackLoops.length, 0,
    `Frame 1 must NEVER bind FBO write texture as sampler read texture: ${JSON.stringify(gl._state.feedbackLoops)}`);

  layer.setFrame(0, mkCpv4Frame(2, 1520));
  gl._state.bufferSubDataCalls = 0;
  layer.tick(1 / 60, { ...DEFAULT_RENDER_OPTIONS, renderMode: 'mesh' }, math3d.m4Identity());
  assert.equal(gl._state.feedbackLoops.length, 0, 'Frame 2 must have 0 FBO feedback loops');

  // Frame 3: verify tightened noise-only GPU One-Euro defaults (4.5 Hz / 0.05 / 12 mm).
  gl._state.uniformLog.length = 0;
  layer.setFrame(0, mkCpv4Frame(3, 1540));
  layer.tick(1 / 60, { ...DEFAULT_RENDER_OPTIONS, renderMode: 'mesh' }, math3d.m4Identity());
  assert.equal(gl._state.feedbackLoops.length, 0, 'Frame 3 must have 0 FBO feedback loops');
  const lastUniform = (name) => {
    for (let i = gl._state.uniformLog.length - 1; i >= 0; i--) {
      if (gl._state.uniformLog[i][0] === name) return gl._state.uniformLog[i][1];
    }
    return undefined;
  };
  assert.equal(lastUniform('uMinCutoff'), 4.5, 'GPU One-Euro default uMinCutoff must be 4.5 Hz');
  assert.equal(lastUniform('uBeta'), 0.05, 'GPU One-Euro default uBeta must be 0.05');
  assert.equal(lastUniform('uOneEuroGateMm'), 12.0, 'GPU One-Euro default gate must be 12 mm');

  const gpuState = layer._sensors.get(0).depthGpu;
  assert.ok(gpuState && gpuState.hasContent());
  assert.equal(gpuState._hasPrev, true, '2nd frame retains prev slot for opt-in interpolation');
  assert.equal(gl._state.bufferSubDataCalls, 0, 'GPU Mesh mode uploads 0 dynamic IBO/VBO bytes!');

  // Warm shader cache, then verify 0 GL readbacks during GPU Mesh, Points, and Splats draw passes.
  const meshOpts = { ...DEFAULT_RENDER_OPTIONS, renderMode: 'mesh', colorMode: 'rgb' };
  const ptsOpts = { ...DEFAULT_RENDER_OPTIONS, renderMode: 'points', colorMode: 'rgb' };
  const splatOpts = { ...DEFAULT_RENDER_OPTIONS, renderMode: 'splats', colorMode: 'rgb' };
  layer.renderOpaque(ctx, meshOpts);
  layer.renderOpaque(ctx, ptsOpts);
  layer.renderOpaque(ctx, splatOpts);

  gl._state.draws.length = 0;
  gl._state.uniformLog.length = 0;
  gl._state.getParamCalls = 0;
  gl._state.isEnabledCalls = 0;
  layer.renderOpaque(ctx, meshOpts);
  assert.equal(lastUniform('uHasPrev'), 0.0, 'per-pixel Z-ray interp must default OFF for multi-shell phase lock');
  assert.equal(lastUniform('uInterpAlpha'), 1.0, 'default uInterpAlpha must be 1.0');
  const meshDraw = gl._state.draws.find((d) => d.kind === 'arrays' && d.mode === gl.TRIANGLES);
  assert.ok(meshDraw, 'GPU Mesh must draw procedural triangles via drawArrays(TRIANGLES)');
  assert.ok(meshDraw.count > 0 && meshDraw.count % 6 === 0, 'GPU Mesh emits 6 vertices per activeRect quad');
  assert.equal(gl._state.getParamCalls, 0, '0 gl.getParameter readbacks in GPU Mesh render');
  assert.equal(gl._state.isEnabledCalls, 0, '0 gl.isEnabled readbacks in GPU Mesh render');

  // Opt-in temporalInterp: true still activates uHasPrev = 1.0.
  gl._state.uniformLog.length = 0;
  layer.renderOpaque(ctx, { ...meshOpts, temporalInterp: true });
  assert.equal(lastUniform('uHasPrev'), 1.0, 'opt-in temporalInterp: true must enable uHasPrev');

  gl._state.draws.length = 0;
  layer.renderOpaque(ctx, ptsOpts);
  layer.renderTransparent(ctx, ptsOpts);
  assert.equal(gl._state.draws.length, 2, 'GPU Points draws core + halo passes');
  assert.equal(gl._state.getParamCalls, 0);

  gl._state.uniformLog.length = 0;
  layer.setFrame(0, mkCpv4Frame(9, 1600));
  layer.tick(1 / 60, { ...splatOpts, holeFillRadius: 1.0, normalSmooth: 0.5 }, math3d.m4Identity());
  assert.ok(lastUniform('uSpatialSigmaMm') <= 14.0, 'Curvature-safe bilateral sigma must stay <= 14 mm');
  assert.equal(lastUniform('uHoleFillRadius'), 1.0, 'Optional opposing-side hole infill uniform binds cleanly');
  assert.equal(lastUniform('uNormalSmooth'), 0.5, 'Optional 3x3 edge-aware normal smoothing uniform binds cleanly');
  gl._state.draws.length = 0;
  gl._state.uniformLog.length = 0;
  gl._state.getParamCalls = 0;
  layer.renderOpaque(ctx, splatOpts);
  layer.renderTransparent(ctx, splatOpts);
  assert.equal(gl._state.draws.length, 2, 'GPU Splats draws core + blend passes');
  assert.equal(gl._state.getParamCalls, 0);
  assert.equal(lastUniform('uSplatAniso'), 0.0, 'GPU Splats defaults uSplatAniso to 0 without inflation');

  // Verify curvature-safe bilateral, opposing-side hole infill, and bubble-free
  // angular-footprint splat sizing across GPU and CPU shaders, with no size inflation.
  assert.ok(depthGpuMod.DEPTH_FILTER_FS.includes('abs(dz) > 22.0'), 'DEPTH_FILTER_FS must gate depth bilateral at 22 mm');
  assert.ok(!depthGpuMod.DEPTH_FILTER_FS.includes('bRad'), 'DEPTH_FILTER_FS must stay 3x3 max (no 5x5 bRad)');
  assert.ok(depthGpuMod.DEPTH_FILTER_FS.includes('abs(zPos - zNeg) <= 45.0'), 'DEPTH_FILTER_FS uses opposing-side 45 mm hole infill');
  assert.ok(depthGpuMod.DEPTH_NORMAL_FS.includes('uNormalSmooth'), 'DEPTH_NORMAL_FS supports edge-aware normal smoothing');
  assert.ok(
    depthGpuMod.GPU_SPLAT_VS.includes('0.55') &&
    depthGpuMod.GPU_SPLAT_VS.includes('angStep * 1.65') &&
    depthGpuMod.GPU_SPLAT_VS.includes('0.013') &&
    !depthGpuMod.GPU_SPLAT_VS.includes('1.55'),
    'GPU_SPLAT_VS keeps >=0.55 minor clamp and 13 mm angular-footprint bubble cap without inflation',
  );
  assert.ok(
    splatsMod.SPLAT_VS.includes('0.55') &&
    splatsMod.SPLAT_VS.includes('angStep * 1.65') &&
    splatsMod.SPLAT_VS.includes('0.024') &&
    !splatsMod.SPLAT_VS.includes('1.55'),
    'CPU SPLAT_VS keeps >=0.55 minor clamp and 24 mm angular-footprint bubble cap without inflation',
  );
  assert.ok(
    depthGpuMod.GPU_POINTS_VS.includes('0.0115 * uPointSize)') &&
    depthGpuMod.GPU_POINTS_VS.includes('max(1.0, uDpr * 1.15)') &&
    pointsMod.POINT_VS.includes('worldDiam = 0.0058 * uModeScale;') &&
    pointsMod.POINT_VS.includes('minCore = min(1.75 * uDpr, maxCore);'),
    'GPU and CPU Points shaders use uninflated sizing',
  );

  // Mobile Android/Mali/Pixel Fold regression: DepthGpuState falls back cleanly to
  // RGBA16F when RGBA32F FBO completeness fails.
  const halfGl = createMockGl();
  let lastTexInternalFmt = null;
  const origTexImg = halfGl.texImage2D.bind(halfGl);
  halfGl.texImage2D = function (...args) {
    lastTexInternalFmt = args[2];
    return origTexImg(...args);
  };
  halfGl.checkFramebufferStatus = function () {
    return lastTexInternalFmt === halfGl.RGBA32F ? 0x8cdd : halfGl.FRAMEBUFFER_COMPLETE;
  };
  const halfGpu = new depthGpuMod.DepthGpuState(halfGl);
  assert.equal(halfGpu.isSupported(), true);
  assert.equal(halfGpu._fmt.internalFormat, halfGl.RGBA32F);
  const halfXy = glUtils.uploadXyTableTexture(halfGl, calib0.xyTable);
  const halfOk = halfGpu.uploadFrame(mkCpv4Frame(10, 1600), calib0, halfXy, { meshSmoothing: 1 });
  assert.equal(halfOk, true, 'DepthGpuState must succeed after falling back from RGBA32F to RGBA16F');
  assert.equal(halfGpu._fmt.internalFormat, halfGl.RGBA16F, 'Fallback format must be RGBA16F');
  assert.equal(halfGpu._fmt.isHalf, true);
  halfGpu.dispose();
  disposeCachedRendererPrograms(halfGl);

  // Verify EnvironmentLayer passes World Morph uniforms to shaders cleanly.
  const env = new EnvironmentLayer(gl);
  env.setSnapshots([{
    sensorId: 0,
    frame: {
      kind: 'xyz', magic: 'CPV1', sensorId: 0, frameId: 1, count: 4,
      positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0]),
      rgb: new Uint8Array(12).fill(180),
      grid: null,
    },
    calib: null,
  }]);
  gl._state.uniformLog.length = 0;
  env.renderOpaque(ctx, {
    visible: true,
    renderMode: 'points',
    colorMode: 'rgb',
    worldMorph: { presetId: 2, prevPresetId: 0, waveRadius: 3.5, waveWidth: 0.5, morphAmount: 1.0, originX: 0.1, originZ: -0.2 },
  });
  assert.equal(lastUniform('uMorphPreset'), 2, 'EnvironmentLayer binds uMorphPreset');
  assert.equal(lastUniform('uMorphWaveRadius'), 3.5, 'EnvironmentLayer binds uMorphWaveRadius');
  assert.equal(lastUniform('uMorphAmount'), 1.0, 'EnvironmentLayer binds uMorphAmount');
  env.dispose();

  // Regression: Blueprint World Morph must mask grid lines by normal alignment so
  // horizontal y == 0 floors never flood solid cyan, and floor fog uses sky morph.
  assert.ok(
    shaderCommon.WORLD_MORPH_GLSL.includes('axisMask = 1.0 - smoothstep(vec3(0.25), vec3(0.85), abs(N))'),
    'Blueprint World Morph must mask grid axes by abs(N) to prevent solid floor flood',
  );
  assert.ok(
    shaderCommon.WORLD_MORPH_GLSL.includes('applySkyWorldMorph'),
    'WORLD_MORPH_GLSL must export applySkyWorldMorph for seamless sky/floor horizon fade',
  );
  const shadersSrc = fs.readFileSync(path.join(REPO_ROOT, 'web/js/engine/shaders.js'), 'utf8');
  assert.ok(
    shadersSrc.includes('skyCol = applySkyWorldMorph(skyCol, viewRay);'),
    'FLOOR_FS horizon fog must use applySkyWorldMorph instead of applying grid lines onto sky fog',
  );
  const engineSrc = fs.readFileSync(path.join(REPO_ROOT, 'web/js/engine/engine.js'), 'utf8');
  assert.ok(
    !/onFrame\(\s*0\s*,/.test(engineSrc),
    'engine.js echo players must pass parsedFrame object (not 0) as first arg to onFrame',
  );

  // GPU Particle Home Scatter writes directly into ParticleField MRT FBO without sampleWorldPoints.
  const pf = new ParticleField(gl, { textureSize: 16, defaults: SUBJECT_PARTICLE_DEFAULTS });
  gl._state.drawBuffersLog.length = 0;
  const didScatter = layer.scatterParticlesHome(pf, math3d.m4Identity(), { reset: true });
  assert.equal(didScatter, true, 'scatterParticlesHome must succeed on GPU for CPV4');
  assert.equal(pf.isSeeded(), true);
  assert.ok(gl._state.drawBuffersLog.some((b) => b.length === 2), 'MRT scatter binds 2 color attachments');

  pf.dispose();
  layer.dispose();
  disposeCachedRendererPrograms(gl);
});

await test('Real-time Live Gap Closure (gap_fill.js), GPU MeshFusion & Live Exposure Match', () => {
  // 1. Static GLSL ES 3.00 lint + zero em-dash + zero protocol/ imports on gap_fill.js
  const gapSrc = fs.readFileSync(path.join(REPO_ROOT, 'web/js/engine/renderers/gap_fill.js'), 'utf8');
  assert.equal(/\u2014/.test(gapSrc), false, 'gap_fill.js must contain zero Unicode em-dashes');
  assert.equal(/from\s+['"][^'"]*protocol\//.test(gapSrc), false, 'gap_fill.js must not import from protocol/');

  const gapShaders = [
    ['GAP_FULLSCREEN_VS', gapFillMod.GAP_FULLSCREEN_VS, 'vs', false],
    ['GAP_PACK_FS', gapFillMod.GAP_PACK_FS, 'fs', false],
    ['GAP_BRIDGE_FS', gapFillMod.GAP_BRIDGE_FS, 'fs', false],
    ['GAP_COMPOSITE_FS', gapFillMod.GAP_COMPOSITE_FS, 'fs', false],
  ];
  for (const [name, src, stage, allowNoVersion] of gapShaders) {
    assert.ok(typeof src === 'string' && src.length > 40, `Missing shader ${name}`);
    assert.ok(src.trimStart().startsWith('#version 300 es'), `${name} must start with #version 300 es`);
    if (stage === 'fs') {
      assert.ok(src.includes('out vec4 fragColor;'), `${name} must declare out vec4 fragColor`);
    }
    assert.equal(allowNoVersion, false);
  }
  assert.ok(
    gapFillMod.GAP_BRIDGE_FS.includes('if (center.a > 0.001)'),
    'GAP_BRIDGE_FS must pass through 100% of live pixels untouched',
  );
  assert.ok(
    gapFillMod.GAP_BRIDGE_FS.includes('hHit && vHit && encHits >= 5'),
    'GAP_BRIDGE_FS must require strict H+V+5-axis enclosure for wide holes (zero leg webbing)',
  );
  assert.ok(
    gapFillMod.GAP_COMPOSITE_FS.includes('gl_FragDepth'),
    'GAP_COMPOSITE_FS must write hardware gl_FragDepth for exact scene occlusion',
  );

  // 2. SubjectGapFillPass mock WebGL2 lifecycle: 0 GL readbacks, 0 feedback loops, 4 draw passes, FBO restore
  const gl = createMockGl();
  const gapPass = new gapFillMod.SubjectGapFillPass(gl);
  assert.equal(gapPass.isSupported(), true);
  const sceneFbo = { id: 999 };
  const proj = math3d.m4Perspective(Math.PI / 3, 16 / 9, 0.05, 50.0);

  gl._state.getParamCalls = 0;
  gl._state.isEnabledCalls = 0;
  gl._state.draws.length = 0;
  gl._state.feedbackLoops.length = 0;
  const began = gapPass.beginCapture(1280, 720, sceneFbo);
  assert.equal(began, true, 'beginCapture must succeed');
  gapPass.finishAndComposite(sceneFbo, proj, { radiusPx: 16 });
  assert.equal(gl._state.draws.length, 4, 'Gap closure runs Pack + Bridge0 + Bridge1 + Composite (4 passes)');
  assert.equal(gl._state.getParamCalls, 0, '0 gl.getParameter readbacks in gap closure');
  assert.equal(gl._state.isEnabledCalls, 0, '0 gl.isEnabled readbacks in gap closure');
  assert.equal(gl._state.feedbackLoops.length, 0, '0 texture feedback loops in gap closure');
  assert.equal(gl._state.fbo, sceneFbo, 'targetFbo must be restored after finishAndComposite');
  gapPass.dispose();

  // 3. Multi-camera GPU MeshFusion + Live Exposure Match via SubjectLayer
  const layer = new SubjectLayer(gl, { enableFusion: true });
  const W = 16, H = 16;
  const xyTable = makePinholeXyTable(W, H, 16, 16, 8, 8);
  const mkCalib = (sid, tx) => ({
    sensorId: sid,
    key: `cal-${sid}`,
    depth: { w: W, h: H, fx: 16, fy: 16, cx: 8, cy: 8 },
    extrinsic: { R: [1, 0, 0, 0, 1, 0, 0, 0, 1], t: [tx, 0, 0] },
    rig: null,
    xyTable,
  });
  const mkFrame = (sid, fgLuma) => {
    const grid = new Uint16Array(W * H);
    let cnt = 0;
    for (let y = 3; y <= 12; y++) {
      for (let x = 3; x <= 12; x++) {
        grid[y * W + x] = 1800;
        cnt++;
      }
    }
    return {
      kind: 'depth',
      magic: 'CPV4',
      sensorId: sid,
      frameKey: `f-${sid}-1`,
      gridW: W,
      gridH: H,
      stepU: 1,
      stepV: 1,
      depthGrid: grid,
      activeRect: [3, 3, 10, 10],
      rgb: new Uint8Array(cnt * 3).fill(180),
      fgLuma,
      count: cnt,
    };
  };

  layer.setSensorCalib(0, mkCalib(0, -0.5));
  layer.setSensorCalib(1, mkCalib(1, 0.5));
  layer.setFrame(0, mkFrame(0, 0.20));
  layer.setFrame(1, mkFrame(1, 0.32));

  const meshFusionOpts = {
    ...DEFAULT_RENDER_OPTIONS,
    renderMode: 'mesh',
    colorMode: 'rgb',
    fusionEnabled: true,
    liveGapFill: true,
    liveHoleFillRadius: 5,
    liveExposureMatch: true,
  };
  layer.tick(1 / 60, meshFusionOpts, math3d.m4Identity());

  const ctx = {
    view: math3d.m4Identity(),
    proj,
    viewProj: proj,
    camPos: [0, 1.2, 2.5],
    projScale: 600,
    dpr: 1,
    time: 1.0,
    captureMat: math3d.m4Identity(),
    lighting: shaderCommon.DEFAULT_LIGHTING,
    directOutput: false,
    exposure: 1.0,
  };
  gl._state.uniformLog.length = 0;
  gl._state.draws.length = 0;
  gl._state.getParamCalls = 0;
  layer.renderOpaque(ctx, meshFusionOpts);
  layer.renderTransparent(ctx, meshFusionOpts);
  assert.equal(gl._state.draws.length, 4, '2 cameras x (Pass 0 opaque + Pass 1 MeshFusion blend) = 4 draws');
  assert.equal(gl._state.getParamCalls, 0, '0 gl.getParameter readbacks during GPU MeshFusion draw');

  const gains = gl._state.uniformLog.filter(([name]) => name === 'uColorGain').map(([, value]) => value);
  assert.ok(gains.length >= 2, 'uColorGain uniform must be bound for each sensor');
  assert.ok(gains[0] > 1.15 && gains[0] <= 1.35, `Darker K0 should lift gently (got ${gains[0]})`);
  assert.ok(gains[1] >= 0.90 && gains[1] <= 1.08, `Reference K1 should stay near 1.0 (got ${gains[1]})`);

  const fuseCountEntry = gl._state.uniformLog.find(([name]) => name === 'uFuseCount');
  assert.ok(fuseCountEntry && fuseCountEntry[1] === 2, 'GPU MeshFusion must bind uFuseCount = 2');

  layer.dispose();
  disposeCachedRendererPrograms(gl);
});

await test('LiveVolumeRenderer: 3D Visual-Hull TSDF GLSL lint, caching, zero readbacks & zero feedback loops', () => {
  const volSrc = fs.readFileSync(path.join(REPO_ROOT, 'web/js/engine/renderers/live_volume.js'), 'utf8');
  assert.equal(/\u2014/.test(volSrc), false, 'live_volume.js must contain zero Unicode em-dashes');
  assert.equal(/from\s+['"][^'"]*protocol\//.test(volSrc), false, 'live_volume.js must not import from protocol/');

  const shaders = [
    ['VOL_FULLSCREEN_VS', liveVolMod.VOL_FULLSCREEN_VS, 'vs'],
    ['VOL_CANON_UPDATE_FS', liveVolMod.VOL_CANON_UPDATE_FS, 'fs'],
    ['VOL_BUILD_FS', liveVolMod.VOL_BUILD_FS, 'fs'],
    ['VOL_SMOOTH_FS', liveVolMod.VOL_SMOOTH_FS, 'fs'],
    ['VOL_COARSE_FS', liveVolMod.VOL_COARSE_FS, 'fs'],
    ['VOL_RAYMARCH_FS', liveVolMod.VOL_RAYMARCH_FS, 'fs'],
    ['VOL_SHADOW_VS', liveVolMod.VOL_SHADOW_VS, 'vs'],
    ['VOL_SHADOW_FS', liveVolMod.VOL_SHADOW_FS, 'fs'],
    ['VOL_REFLECT_FS', liveVolMod.VOL_REFLECT_FS, 'fs'],
  ];
  for (const [name, src, stage] of shaders) {
    assert.ok(typeof src === 'string' && src.trimStart().startsWith('#version 300 es'), `${name} valid GLSL ES 3.00`);
    if (stage === 'fs') {
      assert.ok(src.includes('out vec4 fragColor;'), `${name} declares out vec4 fragColor`);
    }
  }
  assert.ok(liveVolMod.VOL_CANON_UPDATE_FS.includes('layout(location = 1) out vec4 fragColorCol;'), 'VOL_CANON_UPDATE_FS uses MRT for SDF + Color atlas');
  assert.ok(liveVolMod.VOL_BUILD_FS.includes('uCanonSdfVol'), 'VOL_BUILD_FS supports canonical 4D geometry patching');
  assert.ok(liveVolMod.VOL_BUILD_FS.includes('uStepBackMats'), 'VOL_BUILD_FS supports bone-warped temporal TSDF');
  assert.ok(liveVolMod.VOL_BUILD_FS.includes('uMotionFactor'), 'VOL_BUILD_FS supports motion-desync arbitration & zero-drag gating');
  assert.ok(liveVolMod.VOL_RAYMARCH_FS.includes('uCanonColVol'), 'VOL_RAYMARCH_FS supports canonical 4D color memory');
  assert.ok(liveVolMod.VOL_RAYMARCH_FS.includes('uMotionFactor'), 'VOL_RAYMARCH_FS supports motion-adaptive seam feathering');
  assert.ok(liveVolMod.VOL_RAYMARCH_FS.includes('snapGate'), 'VOL_RAYMARCH_FS includes Stage 4A sub-mm live depth snap');
  assert.ok(liveVolMod.VOL_RAYMARCH_FS.includes('selfShadow'), 'VOL_RAYMARCH_FS includes Stage 4B 3D SDF directional self-shadowing');
  assert.ok(liveVolMod.VOL_RAYMARCH_FS.includes('chromaGuard'), 'VOL_RAYMARCH_FS includes Stage 4D localized magenta seam guard');
  assert.ok(liveVolMod.VOL_RAYMARCH_FS.includes('borderFade'), 'VOL_RAYMARCH_FS includes Stage 5A 4-ring silhouette border feathering');
  assert.ok(liveVolMod.VOL_RAYMARCH_FS.includes('fovFade'), 'VOL_RAYMARCH_FS includes Stage 5A 24-px frustum-edge feathering');
  assert.ok(liveVolMod.VOL_RAYMARCH_FS.includes('camWLow') && liveVolMod.VOL_RAYMARCH_FS.includes('camWHigh'), 'VOL_RAYMARCH_FS includes Stage 5A 2-band Laplacian multi-frequency seam blend');
  assert.ok(liveVolMod.VOL_RAYMARCH_FS.includes('skinMask') && liveVolMod.VOL_RAYMARCH_FS.includes('wrapSkin'), 'VOL_RAYMARCH_FS includes Stage 5B chromaticity-gated skin subsurface scattering');
  assert.ok(liveVolMod.VOL_RAYMARCH_FS.includes('studioIrr') && liveVolMod.VOL_RAYMARCH_FS.includes('envRefl'), 'VOL_RAYMARCH_FS includes Stage 5B unified studio relighting & HDR softbox IBL');
  assert.ok(liveVolMod.VOL_RAYMARCH_FS.includes('coneTan') && liveVolMod.VOL_RAYMARCH_FS.includes('aaAlpha') && liveVolMod.VOL_RAYMARCH_FS.includes('gradMag'), 'VOL_RAYMARCH_FS includes Stage 6 Eikonal cone-traced SDF silhouette AA');
  assert.ok(liveVolMod.VOL_SMOOTH_FS.includes('airCnt'), 'VOL_SMOOTH_FS includes Stage 7 zero-tap floating ToF crumb suppression');
  assert.ok(liveVolMod.VOL_RAYMARCH_FS.includes('cavityAo') && liveVolMod.VOL_RAYMARCH_FS.includes('minVis'), 'VOL_RAYMARCH_FS includes Stage 7 curvature cavity AO & 7-tap soft-cone self-shadows');
  assert.ok(liveVolMod.VOL_RAYMARCH_FS.includes('bestCam') && liveVolMod.VOL_RAYMARCH_FS.includes('lumaRatio'), 'VOL_RAYMARCH_FS includes Stage 7 zero-pass FidelityFX CAS micro-sharpening');
  assert.ok(liveVolMod.VOL_RAYMARCH_FS.includes('clothMask') && liveVolMod.VOL_RAYMARCH_FS.includes('hairMask') && liveVolMod.VOL_RAYMARCH_FS.includes('Lrim'), 'VOL_RAYMARCH_FS includes Stage 7 material-aware cloth/skin/hair BRDF & 3-point cinema lighting');
  assert.ok(liveVolMod.VOL_RAYMARCH_FS.includes('violetMask'), 'VOL_RAYMARCH_FS includes Stage 7 dark-shadow violet sensor cleanup');
  assert.ok(liveVolMod.VOL_RAYMARCH_FS.includes('vec3(0.32, 0.74, 0.59)') && liveVolMod.VOL_SHADOW_FS.includes('vec3(0.32, 0.74, 0.59)'), 'VOL_RAYMARCH_FS and VOL_SHADOW_FS share unified 48-deg studio key direction');
  assert.ok(liveVolMod.VOL_BUILD_FS.includes('negTruncM') && liveVolMod.VOL_BUILD_FS.includes('bandFade') && liveVolMod.VOL_BUILD_FS.includes('isInternalHole'), 'VOL_BUILD_FS includes thin-shell asymmetric back-truncation, continuous bandFade & bidirectional open-air carving');
  assert.ok(liveVolMod.VOL_RAYMARCH_FS.includes('gl_FragDepth'), 'VOL_RAYMARCH_FS writes hardware gl_FragDepth');
  assert.ok(liveVolMod.VOL_RAYMARCH_FS.includes('uCoarseVol'), 'VOL_RAYMARCH_FS uses coarse empty-space skipping');
  assert.ok(liveVolMod.VOL_RAYMARCH_FS.includes('uColorMat'), 'VOL_RAYMARCH_FS uses overlap-solved 3x3 color matrix');
  assert.ok(liveVolMod.VOL_RAYMARCH_FS.includes('uNormalTex0'), 'VOL_RAYMARCH_FS injects 640x576 live ToF normals');
  assert.ok(liveVolMod.VOL_BUILD_FS.includes('uPrevVol'), 'VOL_BUILD_FS supports motion-gated temporal TSDF');
  assert.ok(liveVolMod.VOL_BUILD_FS.includes('uNormalTex0'), 'VOL_BUILD_FS uses normal-weighted cos^2 TSDF');
  assert.equal(/uDepthTex\[/.test(liveVolMod.VOL_BUILD_FS), false, 'No dynamic sampler array indexing in VOL_BUILD_FS');
  assert.equal(/uColorTex\[/.test(liveVolMod.VOL_RAYMARCH_FS), false, 'No dynamic sampler array indexing in VOL_RAYMARCH_FS');
  assert.equal(/uColorTex\[/.test(liveVolMod.VOL_CANON_UPDATE_FS), false, 'No dynamic sampler array indexing in VOL_CANON_UPDATE_FS');
  assert.equal(/uColorTex\[/.test(liveVolMod.VOL_REFLECT_FS), false, 'No dynamic sampler array indexing in VOL_REFLECT_FS');

  // Verify SkeletonWarpTracker hygiene & exact rigid fwd/inv round-trip across a 90-deg turn
  const warpSrc = fs.readFileSync(path.join(REPO_ROOT, 'web/js/engine/renderers/skeleton_warp.js'), 'utf8');
  assert.equal(/\u2014/.test(warpSrc), false, 'skeleton_warp.js must contain zero Unicode em-dashes');
  assert.equal(/from\s+['"][^'"]*protocol\//.test(warpSrc), false, 'skeleton_warp.js must not import from protocol/');

  const tracker = new skelWarpMod.SkeletonWarpTracker();
  const poseA = {
    0: [0.0, 1.62, 0.06, 0.9],
    5: [0.18, 1.42, 0.0, 0.9],
    6: [-0.18, 1.42, 0.0, 0.9],
    9: [0.42, 1.05, 0.04, 0.9],
    10: [-0.42, 1.05, 0.04, 0.9],
    11: [0.10, 0.94, 0.0, 0.9],
    12: [-0.10, 0.94, 0.0, 0.9],
  };
  // Rotate 90 deg around Y (x' = z, z' = -x) and shift +0.15 m in X
  const poseB = {};
  for (const [k, v] of Object.entries(poseA)) {
    poseB[k] = [v[2] + 0.15, v[1], -v[0], v[3]];
  }
  assert.equal(tracker.update(poseA, null, 1000), true, 'SkeletonWarpTracker seeds canonical bones');
  assert.equal(tracker.hasCanon, true);
  assert.equal(tracker.update(poseB, null, 1033), true, 'SkeletonWarpTracker updates across 90-deg turn');
  assert.equal(tracker.hasStepWarp, true, 'Step-back warp active for smooth motion');
  assert.ok(tracker.maxSpeedMps > 1.0, `Fast 90-deg turn reports high peak bone velocity (got ${tracker.maxSpeedMps.toFixed(2)} m/s)`);
  // Verify exact rigid inverse: invMats[0] * fwdMats[0] == I
  const mulM4 = (A, B) => {
    const C = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        C[c * 4 + r] = A[0 * 4 + r] * B[c * 4 + 0] + A[1 * 4 + r] * B[c * 4 + 1] + A[2 * 4 + r] * B[c * 4 + 2] + A[3 * 4 + r] * B[c * 4 + 3];
      }
    }
    return C;
  };
  const prod = mulM4(tracker.invMats.subarray(0, 16), tracker.fwdMats.subarray(0, 16));
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      const exp = r === c ? 1 : 0;
      assert.ok(Math.abs(prod[c * 4 + r] - exp) < 1e-4, `inv*fwd torso mat[${r},${c}] == ${exp}`);
    }
  }

  // Verify OverlapColorCalibrator hygiene & 3x3 matrix convergence on synthetic purple-cast camera
  const harmSrc = fs.readFileSync(path.join(REPO_ROOT, 'web/js/engine/renderers/color_harmonize.js'), 'utf8');
  assert.equal(/\u2014/.test(harmSrc), false, 'color_harmonize.js must contain zero Unicode em-dashes');
  assert.equal(/from\s+['"][^'"]*protocol\//.test(harmSrc), false, 'color_harmonize.js must not import from protocol/');

  // Synthetic test: Cam 0 is 0.65x dimmer AND has a magenta cast (low green, extra blue)
  const synthPairs = [];
  const palette = [
    [0.55, 0.34, 0.24], // skin tone
    [0.48, 0.29, 0.20], // warm cheek
    [0.52, 0.51, 0.50], // white sweatshirt
    [0.24, 0.22, 0.19], // khaki pants
    [0.14, 0.10, 0.08], // beard/hair
    [0.38, 0.36, 0.35], // light cloth
  ];
  for (let rep = 0; rep < 6; rep++) {
    for (const ref of palette) {
      const cam0 = [ref[0] * 0.65, ref[1] * 0.52, ref[2] * 0.78 + ref[0] * 0.06];
      synthPairs.push({ a: 0, b: 1, ca: cam0, cb: ref, w: 1.0 });
    }
  }
  const mats = colorHarmMod.solveOverlapColorMatrices(2, synthPairs, [[1.2, 1.2, 1.2], [1, 1, 1]]);
  const applyM = (m, c) => [
    m[0] * c[0] + m[3] * c[1] + m[6] * c[2],
    m[1] * c[0] + m[4] * c[1] + m[7] * c[2],
    m[2] * c[0] + m[5] * c[1] + m[8] * c[2],
  ];
  const skinRef = [0.55, 0.34, 0.24];
  const skinCam0 = [skinRef[0] * 0.65, skinRef[1] * 0.52, skinRef[2] * 0.78 + skinRef[0] * 0.06];
  const out0 = applyM(mats[0], skinCam0);
  const out1 = applyM(mats[1], skinRef);
  const errBefore = Math.hypot(skinCam0[0] - skinRef[0], skinCam0[1] - skinRef[1], skinCam0[2] - skinRef[2]);
  const errAfter = Math.hypot(out0[0] - out1[0], out0[1] - out1[1], out0[2] - out1[2]);
  assert.ok(errAfter < errBefore * 0.20, `3x3 overlap color matrix cuts skin mismatch >5x (${errBefore.toFixed(3)} -> ${errAfter.toFixed(3)})`);

  const gl = createMockGl();
  const layer = new SubjectLayer(gl, { enableFusion: true });
  const vol = new liveVolMod.LiveVolumeRenderer(gl);
  assert.equal(vol.isSupported(), true);

  const W = 16, H = 16;
  const xyTable = makePinholeXyTable(W, H, 16, 16, 8, 8);
  const mkCalib = (sid, tx) => ({
    sensorId: sid,
    key: `vcal-${sid}`,
    depth: { w: W, h: H, fx: 16, fy: 16, cx: 8, cy: 8, dist: [0, 0, 0, 0, 0, 0, 0, 0] },
    extrinsic: { R: [1, 0, 0, 0, 1, 0, 0, 0, 1], t: [tx, 0, 0] },
    rig: null,
    xyTable,
  });
  const mkFrame = (sid) => {
    const grid = new Uint16Array(W * H);
    let cnt = 0;
    for (let y = 3; y <= 12; y++) {
      for (let x = 3; x <= 12; x++) {
        grid[y * W + x] = 1800;
        cnt++;
      }
    }
    return {
      kind: 'depth', magic: 'CPV4', sensorId: sid, frameKey: `vf-${sid}`,
      gridW: W, gridH: H, stepU: 1, stepV: 1,
      depthGrid: grid, activeRect: [3, 3, 10, 10],
      rgb: new Uint8Array(cnt * 3).fill(180), count: cnt,
    };
  };
  layer.setSensorCalib(0, mkCalib(0, -0.5));
  layer.setSensorCalib(1, mkCalib(1, 0.5));
  layer.setFrame(0, mkFrame(0));
  layer.setFrame(1, mkFrame(1));

  const opts = {
    ...DEFAULT_RENDER_OPTIONS,
    renderMode: 'mesh', colorMode: 'rgb', liveGapFill: true, liveGapRadiusPx: 16, liveHoleFillRadius: 5,
  };
  layer.tick(1 / 60, opts, math3d.m4Identity());
  const volData = layer.getGpuVolumeData(opts, math3d.m4Identity());
  assert.ok(volData && volData.items.length === 2, 'getGpuVolumeData returns 2 CPV4 camera items');

  const proj = math3d.m4Perspective(Math.PI / 3, 16 / 9, 0.05, 50.0);
  const view = math3d.m4LookAt([0, 1.2, 2.5], [0, 1.0, 0], [0, 1, 0]);
  const ctx = {
    view, proj, viewProj: math3d.m4Mul(proj, view), camPos: [0, 1.2, 2.5],
    viewportW: 1280, viewportH: 720, projScale: 600, dpr: 1, time: 1.0,
    captureMat: math3d.m4Identity(), lighting: shaderCommon.DEFAULT_LIGHTING, directOutput: false, exposure: 1.0,
  };
  const sceneFbo = { id: 777 };

  // Frame 1: builds 3D volume (build + 2 smooth passes) + 1 raymarch pass
  gl._state.getParamCalls = 0;
  gl._state.isEnabledCalls = 0;
  gl._state.feedbackLoops.length = 0;
  gl._state.draws.length = 0;
  const ok1 = vol.render(volData.items, ctx, opts, sceneFbo, volData.buildSig);
  assert.equal(ok1, true, 'First LiveVolumeRenderer.render succeeds');
  assert.equal(gl._state.getParamCalls, 0, '0 gl.getParameter readbacks');
  assert.equal(gl._state.isEnabledCalls, 0, '0 gl.isEnabled readbacks');
  assert.equal(gl._state.feedbackLoops.length, 0, '0 texture feedback loops');
  assert.equal(gl._state.fbo, sceneFbo, 'targetFbo restored');
  assert.equal(gl._state.draws.length, liveVolMod.VOL_NZ * 3 + liveVolMod.COARSE_NZ + 1, 'Build + 2 smooth + coarse skip + 1 raymarch');

  // Frame 2 (camera orbit, same Kinect frames, showFloor: true): skips 3D build -> 1 raymarch + 1 floor shadow + 1 basalt reflection!
  gl._state.draws.length = 0;
  const ok2 = vol.render(volData.items, ctx, { ...opts, showFloor: true }, sceneFbo, volData.buildSig);
  assert.equal(ok2, true, 'Cached-volume orbit render with volumetric floor shadow + basalt reflection succeeds');
  assert.equal(gl._state.draws.length, 3, 'Cached orbit with showFloor runs 1 raymarch + 1 floor shadow + 1 floor reflection draw');

  // Frame 2b (cached orbit, showFloor: false): ONLY 1 raymarch draw!
  gl._state.draws.length = 0;
  const ok2b = vol.render(volData.items, ctx, { ...opts, showFloor: false }, sceneFbo, volData.buildSig);
  assert.equal(ok2b, true, 'Cached-volume orbit without floor succeeds');
  assert.equal(gl._state.draws.length, 1, 'Cached orbit without floor runs ONLY 1 raymarch draw');

  // Frame 3 (new Kinect frame + live skeleton): exercises Stage 3 Fusion4D MRT
  // canonical atlas update + bone-warped temporal ping-pong with 0 feedback loops!
  layer.setFrame(0, { ...mkFrame(0), frameKey: 'vf-0-next' });
  layer.tick(1 / 60, opts, math3d.m4Identity());
  const volData2 = layer.getGpuVolumeData(opts, math3d.m4Identity());
  gl._state.feedbackLoops.length = 0;
  gl._state.draws.length = 0;
  const ok3 = vol.render(volData2.items, ctx, { ...opts, liveTemporalMemory: true, skeletonJoints: poseA }, sceneFbo, volData2.buildSig);
  assert.equal(ok3, true, 'Stage 3 Fusion4D canonical MRT + temporal TSDF succeeds');
  assert.equal(vol._hasCanonData, true, 'Canonical 4D SDF + color atlas populated');
  assert.equal(gl._state.feedbackLoops.length, 0, '0 feedback loops during Fusion4D canonical MRT + temporal TSDF');

  // Frame 4 (rotated poseB): exercises fast motion factor, motion-desync gating & step-back bone warp!
  layer.setFrame(0, { ...mkFrame(0), frameKey: 'vf-0-turn' });
  layer.tick(1 / 60, opts, math3d.m4Identity());
  const volData3 = layer.getGpuVolumeData(opts, math3d.m4Identity());
  gl._state.feedbackLoops.length = 0;
  const ok4 = vol.render(volData3.items, { ...ctx, time: 1.033 }, { ...opts, liveTemporalMemory: true, skeletonJoints: poseB }, sceneFbo, volData3.buildSig);
  assert.equal(ok4, true, 'Stage 3/4 rotated pose render succeeds');
  assert.ok(vol._motionFactor > 0.5, `Fast turn raises _motionFactor (got ${vol._motionFactor.toFixed(2)})`);
  assert.equal(gl._state.feedbackLoops.length, 0, '0 feedback loops during canonical MRT ping-pong');

  // Verify DepthGpuState CTEX freshness expiry & frameId skew rejection (prevents color trailing!)
  const gpuCtex = new depthGpuMod.DepthGpuState(gl);
  const xyTexMock = { tex: gl.createTexture(), width: W, height: H };
  const ctexCalib = {
    ...mkCalib(0, 0),
    color: { w: 64, h: 64, fx: 50, fy: 50, cx: 32, cy: 32, dist: [0, 0, 0, 0, 0, 0, 0, 0] },
  };
  let closedCount = 0;
  const mkBmp = () => ({ width: 32, height: 32, close() { closedCount++; } });
  const baseF = mkFrame(0);
  assert.equal(gpuCtex.isCtexFresh(1), false, 'Fresh DepthGpuState starts with no fresh CTEX');
  gpuCtex.uploadFrame({ ...baseF, frameId: 10, frameKey: 'ct-10', texture: { frameId: 10, bitmap: mkBmp(), crop: [0, 0, 1, 1] } }, ctexCalib, xyTexMock);
  assert.equal(gpuCtex.isCtexFresh(0), true, 'Matched CTEX is fresh at age 0');
  gpuCtex.uploadFrame({ ...baseF, frameId: 11, frameKey: 'ct-11' }, ctexCalib, xyTexMock);
  assert.equal(gpuCtex.isCtexFresh(0), false, 'Missed 1 CTEX frame fails age-0 check');
  assert.equal(gpuCtex.isCtexFresh(1), true, 'Missed 1 CTEX frame still allowed for age-1 still mode');
  gpuCtex.uploadFrame({ ...baseF, frameId: 12, frameKey: 'ct-12' }, ctexCalib, xyTexMock);
  assert.equal(gpuCtex.isCtexFresh(1), false, 'Missed 2 CTEX frames expires stale CTEX cleanly');
  gpuCtex.uploadFrame({ ...baseF, frameId: 20, frameKey: 'ct-20', texture: { frameId: 10, bitmap: mkBmp(), crop: [0, 0, 1, 1] } }, ctexCalib, xyTexMock);
  assert.equal(gpuCtex.isCtexFresh(1), false, 'Skewed CTEX (>2 frames behind) is rejected');
  assert.equal(closedCount, 2, 'Both accepted and rejected CTEX ImageBitmaps are closed cleanly');
  gpuCtex.dispose();

  vol.dispose();
  layer.dispose();
  disposeCachedRendererPrograms(gl);
});

await test('Playback stability regressions: SkeletonWarp outlier filter, CTEX Schmitt latch, uCamFresh & persist flying-pixel guard', () => {
  // 1. SkeletonWarpTracker rejects 1-frame isolated limb teleports (>24 cm)
  //    without snapping, yet accepts 2-frame confirmed moves & coherent turns.
  const tracker = new skelWarpMod.SkeletonWarpTracker();
  const basePose = {
    0: [0.0, 1.62, 0.06, 0.9],
    5: [0.18, 1.42, 0.0, 0.9],
    6: [-0.18, 1.42, 0.0, 0.9],
    7: [0.28, 1.20, 0.02, 0.9],
    8: [-0.28, 1.20, 0.02, 0.9],
    9: [0.36, 1.02, 0.04, 0.9],
    10: [-0.36, 1.02, 0.04, 0.9],
    11: [0.10, 0.94, 0.0, 0.9],
    12: [-0.10, 0.94, 0.0, 0.9],
  };
  assert.equal(tracker.update(basePose, null, 1000), true);
  // Settle for 1 frame
  assert.equal(tracker.update(basePose, null, 1033), true);
  // Single-frame 85 cm right-wrist glitch (joint 10)
  const spikePose = { ...basePose, 10: [0.49, 1.02, 0.04, 0.9] };
  assert.equal(tracker.update(spikePose, null, 1066), true);
  assert.ok(tracker.maxSpeedMps < 0.8, `1-frame isolated wrist glitch must be rejected (got speed=${tracker.maxSpeedMps.toFixed(2)})`);
  const clean10 = tracker._cleanJoints.get('10');
  assert.ok(clean10 && Math.abs(clean10[0] - (-0.36)) < 0.02, `joint 10 held near -0.36, got ${clean10}`);
  // Returns to normal next frame -> pending spike cleared
  assert.equal(tracker.update(basePose, null, 1100), true);
  assert.equal(tracker._pendingSpike.size, 0, 'transient spike cleared when normal pose resumes');
  // Persistent 2-frame move at joint 10 -> accepted on 2nd consecutive frame
  const realMove = { ...basePose, 10: [-0.70, 1.15, 0.12, 0.9] };
  tracker.update(realMove, null, 1133); // 1st frame held as pending
  assert.ok(Math.abs(tracker._cleanJoints.get('10')[0] - (-0.36)) < 0.02, '1st frame of sudden limb move held pending confirmation');
  tracker.update(realMove, null, 1166); // 2nd consecutive frame confirms!
  assert.ok(Math.abs(tracker._cleanJoints.get('10')[0] - (-0.70)) < 0.02, '2nd consecutive frame confirms genuine move');

  // 2. LiveVolumeRenderer depth-delta motion detector, Schmitt-trigger CTEX latch,
  //    and uCamFresh dropped-frame attenuation.
  const gl = createMockGl();
  const layer = new SubjectLayer(gl, { enableFusion: true });
  const vol = new liveVolMod.LiveVolumeRenderer(gl);
  const W = 24, H = 24;
  const xyTable = makePinholeXyTable(W, H, 24, 24, 12, 12);
  const mkCalib = (sid, tx) => ({
    sensorId: sid, key: `reg-cal-${sid}`,
    depth: { w: W, h: H, fx: 24, fy: 24, cx: 12, cy: 12, dist: [0, 0, 0, 0, 0, 0, 0, 0] },
    color: { w: 32, h: 32, fx: 24, fy: 24, cx: 16, cy: 16, dist: [0, 0, 0, 0, 0, 0, 0, 0] },
    extrinsic: { R: [1, 0, 0, 0, 1, 0, 0, 0, 1], t: [tx, 0, 0] },
    rig: null, xyTable,
  });
  const mkGridFrame = (sid, fid, zBase, zWave = 0, withCtex = true) => {
    const grid = new Uint16Array(W * H);
    let cnt = 0;
    for (let y = 4; y < 20; y++) {
      for (let x = 4; x < 20; x++) {
        const dz = (x >= 12) ? zWave : -zWave; // zero-mean in-place depth twist!
        grid[y * W + x] = zBase + dz;
        cnt++;
      }
    }
    const bmp = withCtex ? { width: 32, height: 32, close() {} } : null;
    const colBmp = { width: W, height: H, close() {} };
    return {
      kind: 'depth', magic: 'CPV4', sensorId: sid, frameId: fid,
      frameKey: `reg-${sid}-${fid}-${zWave}`,
      gridW: W, gridH: H, stepU: 1, stepV: 1,
      depthGrid: grid, activeRect: [4, 4, 16, 16],
      colorBitmap: colBmp,
      texture: bmp ? { frameId: fid, bitmap: bmp, crop: [0, 0, 1, 1] } : null,
      rgb: new Uint8Array(cnt * 3).fill(180), count: cnt,
    };
  };
  layer.setSensorCalib(0, mkCalib(0, -0.4));
  layer.setSensorCalib(1, mkCalib(1, 0.4));
  const opts = { ...DEFAULT_RENDER_OPTIONS, renderMode: 'mesh', colorMode: 'rgb', liveGapFill: true, meshTextureEnabled: true };
  const proj = math3d.m4Perspective(Math.PI / 3, 16 / 9, 0.05, 50.0);
  const view = math3d.m4LookAt([0, 1.2, 2.5], [0, 1.0, 0], [0, 1, 0]);
  const mkCtx = (t) => ({
    view, proj, viewProj: math3d.m4Mul(proj, view), camPos: [0, 1.2, 2.5],
    viewportW: 640, viewportH: 360, projScale: 300, dpr: 1, time: t,
    captureMat: math3d.m4Identity(), lighting: shaderCommon.DEFAULT_LIGHTING, directOutput: false, exposure: 1.0,
  });
  const sceneFbo = { id: 888 };

  // Feed 6 genuinely still frames -> CTEX Schmitt latch turns ON cleanly after >=5 still frames.
  for (let i = 0; i < 6; i++) {
    layer.setFrame(0, mkGridFrame(0, 100 + i, 1800, 0, true));
    layer.setFrame(1, mkGridFrame(1, 100 + i, 1800, 0, true));
    layer.tick(1 / 30, opts, math3d.m4Identity());
    const vd = layer.getGpuVolumeData(opts, math3d.m4Identity());
    vol.render(vd.items, mkCtx(1.0 + i * 0.033), opts, sceneFbo, vd.buildSig);
  }
  assert.equal(vol._ctexLatched, true, 'CTEX latches ON after >=5 genuinely still frames');
  assert.equal(vol._uHasCtex[0], 1.0, 'uHasCtex[0] enabled when latched still');
  assert.equal(vol._uCamFresh[0], 1.0, 'synced frameIds keep uCamFresh=1.0');
  assert.equal(vol._uCamFresh[1], 1.0, 'synced frameIds keep uCamFresh=1.0');

  // Now feed an in-place zero-centroid depth twist (left -70mm, right +70mm) + dropped cam0 frame!
  layer.setFrame(0, mkGridFrame(0, 105, 1800, 0, true)); // cam0 stayed at fid 105 (dropped 106!)
  layer.setFrame(1, mkGridFrame(1, 106, 1800, 70, true)); // cam1 moved to fid 106 with in-place twist
  layer.tick(1 / 30, opts, math3d.m4Identity());
  const vdMove = layer.getGpuVolumeData(opts, math3d.m4Identity());
  vol.render(vdMove.items, mkCtx(1.0 + 6 * 0.033), opts, sceneFbo, vdMove.buildSig);
  assert.ok(vol._depthSpeedMps > 0.5, `in-place depth twist detected by _depthSpeedMps (got ${vol._depthSpeedMps.toFixed(2)})`);
  assert.equal(vol._ctexLatched, false, 'CTEX Schmitt latch drops OFF immediately during motion');
  assert.equal(vol._uHasCtex[0], 0.0, 'uHasCtex disabled during motion to stay on 0ms colorBitmap');
  assert.ok(vol._uCamFresh[0] < 0.65 && vol._uCamFresh[1] === 1.0, `lagging cam0 attenuated (got [${vol._uCamFresh[0].toFixed(2)}, ${vol._uCamFresh[1].toFixed(2)}])`);

  // Unsynced cameras (frameId spread > 4) must NOT trigger uCamFresh attenuation.
  layer.setFrame(0, mkGridFrame(0, 500, 1800, 0, false));
  layer.setFrame(1, mkGridFrame(1, 520, 1800, 0, false));
  layer.tick(1 / 30, opts, math3d.m4Identity());
  const vdUnsync = layer.getGpuVolumeData(opts, math3d.m4Identity());
  vol.render(vdUnsync.items, mkCtx(1.0 + 7 * 0.033), opts, sceneFbo, vdUnsync.buildSig);
  assert.equal(vol._uCamFresh[0], 1.0, 'unsynced spread (>4) leaves cam0 uCamFresh=1.0');
  assert.equal(vol._uCamFresh[1], 1.0, 'unsynced spread (>4) leaves cam1 uCamFresh=1.0');

  // 3. SubjectLayer persist-mode unpacker strips isolated flying-pixel depth crumbs (>256 total grid).
  const flyGrid = new Uint16Array(W * H);
  for (let y = 4; y < 20; y++) {
    for (let x = 4; x < 20; x++) {
      flyGrid[y * W + x] = 1800;
    }
  }
  flyGrid[12 * W + 12] = 600; // isolated 1.2 m flying-pixel spike surrounded by 1800 mm neighbors
  const flyFrame = {
    kind: 'depth', magic: 'CPV4', sensorId: 0, frameId: 200, frameKey: 'fly-test',
    gridW: W, gridH: H, stepU: 1, stepV: 1,
    depthGrid: flyGrid, activeRect: [4, 4, 16, 16],
    rgb: new Uint8Array(256 * 3).fill(180), count: 256,
  };
  const layerFly = new SubjectLayer(gl);
  layerFly.setSensorCalib(0, mkCalib(0, 0));
  layerFly.setFrame(0, flyFrame);
  layerFly.tick(1 / 30, { ...DEFAULT_RENDER_OPTIONS, renderMode: 'persist' }, math3d.m4Identity());
  const pts = layerFly.sampleWorldPoints(Infinity, math3d.m4Identity());
  assert.equal(pts.count, 255, `flying-pixel guard dropped exactly the 1 isolated spike (got count=${pts.count})`);

  layerFly.dispose();
  vol.dispose();
  layer.dispose();
  disposeCachedRendererPrograms(gl);
});

console.log(`\nSummary: ${passed} passed, ${failed} failed`);
if (failed > 0) process.exit(1);
