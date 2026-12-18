// Unit tests and static GLSL ES 3.00 lint for web/js/engine/shaders.js and particles.js.
// Run: node tests_js/test_fx_env.mjs

import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import * as shaders from '../web/js/engine/shaders.js';
import * as particles from '../web/js/engine/particles.js';
import {
  ENV_PARTICLE_DEFAULTS,
  PARTICLE_COLOR_FS,
  PARTICLE_POSITION_FS,
  PARTICLE_RENDER_FS,
  PARTICLE_RENDER_VS,
  PARTICLE_VELOCITY_FS,
  ParticleField,
  SUBJECT_PARTICLE_DEFAULTS,
  sampleStratifiedHomes,
} from '../web/js/engine/particles.js';
import { DEFAULT_LIGHTING, MAX_SHADER_SENSORS } from '../web/js/engine/shader_common.js';
import { m4Identity } from '../web/js/engine/math3d.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..');

let passed = 0;
function test(name, fn) {
  fn();
  passed++;
  console.log(`PASS  ${name}`);
}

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
  assert.equal(stack.length, 0, `${label}: unclosed delimiters remaining: ${stack.join('')}`);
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

function lintGlsl(name, src, { stage, expectDirectOut, maxVsSamplers = 1 }) {
  assert.equal(typeof src, 'string', `${name} must be a string`);
  assert.ok(src.startsWith('#version 300 es\n'), `${name} must start with '#version 300 es'`);
  assert.ok(src.includes('precision highp float;'), `${name} missing highp float`);
  assert.ok(src.includes('precision highp int;'), `${name} missing highp int`);
  assert.ok(src.includes('precision highp sampler2D;'), `${name} missing highp sampler2D`);

  const code = stripGlslComments(src);
  checkBalanced(code, name);

  // No GLSL ES 1.00 legacy tokens.
  const legacyTokens = [
    'attribute',
    'varying',
    'texture2D',
    'texture2DProj',
    'texture2DLod',
    'textureCube',
    'gl_FragColor',
    'gl_FragData',
  ];
  for (const tok of legacyTokens) {
    assert.ok(!new RegExp(`\\b${tok}\\b`).test(code), `${name} contains GLSL 1.00 token '${tok}'`);
  }

  // No duplicate AGX_INSET / AGX_OUTSET declarations.
  const agxInsetDecls = code.match(/\bconst\s+mat3\s+AGX_INSET\b/g) || [];
  assert.ok(agxInsetDecls.length <= 1, `${name} duplicates AGX_INSET (${agxInsetDecls.length})`);
  const agxOutsetDecls = code.match(/\bconst\s+mat3\s+AGX_OUTSET\b/g) || [];
  assert.ok(agxOutsetDecls.length <= 1, `${name} duplicates AGX_OUTSET (${agxOutsetDecls.length})`);

  // No duplicate uniform declarations within a single shader.
  const uniforms = extractUniforms(code);
  const seenUniforms = new Set();
  for (const u of uniforms) {
    assert.ok(!seenUniforms.has(u.name), `${name} has duplicate uniform '${u.name}'`);
    seenUniforms.add(u.name);
  }

  // No duplicate function definitions.
  const fnRe = /(?:^|[\n;}])\s*(?:void|bool|int|uint|float|[biu]?vec[234]|mat[234](?:x[234])?)\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*\{/g;
  const seenFns = new Set();
  let fm;
  while ((fm = fnRe.exec(code)) !== null) {
    const fnName = fm[1];
    const params = fm[2];
    assert.ok(!seenFns.has(fnName), `${name} has duplicate function '${fnName}'`);
    seenFns.add(fnName);
    // No fixed-size (or any) array function parameters (mobile/Pixel Fold driver bug).
    assert.ok(
      !/\[[^\]]*\]/.test(params),
      `${name}: function '${fnName}' has array parameter: (${params})`
    );
  }
  assert.ok(seenFns.has('main'), `${name} missing void main()`);

  // No inverted literal smoothstep(edge0, edge1, ...) where edge0 >= edge1 (UB in GLSL ES 3.00).
  const ssRe = /\bsmoothstep\s*\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,/g;
  let sm;
  while ((sm = ssRe.exec(code)) !== null) {
    const e0 = Number(sm[1]);
    const e1 = Number(sm[2]);
    assert.ok(e0 < e1, `${name}: inverted/degenerate smoothstep(${e0}, ${e1}, ...)`);
  }

  // No raw normalize() (must use safeNormalize).
  assert.ok(!/\bnormalize\s*\(/.test(code), `${name} uses raw normalize() instead of safeNormalize()`);

  // Stage-specific checks.
  if (stage === 'vs') {
    const samplers = uniforms.filter((u) => u.type.startsWith('sampler'));
    assert.ok(
      samplers.length <= maxVsSamplers,
      `${name} has ${samplers.length} VS samplers (max ${maxVsSamplers})`
    );
    const outs = extractTopLevelIo(code, 'out');
    assert.ok(outs.length <= 6, `${name} has ${outs.length} VS out varyings (max 6)`);
    assert.ok(/\bgl_Position\b/.test(code), `${name} must write gl_Position`);
    assert.ok(!seenUniforms.has('uDirectOutput'), `${name} VS should not declare uDirectOutput`);
  } else {
    const ins = extractTopLevelIo(code, 'in');
    assert.ok(ins.length <= 6, `${name} has ${ins.length} FS in varyings (max 6)`);
    const outs = extractTopLevelIo(code, 'out');
    assert.equal(outs.length, 1, `${name} should declare exactly 1 fragment out`);
    if (expectDirectOut) {
      assert.ok(seenUniforms.has('uDirectOutput'), `${name} missing uDirectOutput`);
      assert.ok(seenUniforms.has('uDirectExposure'), `${name} missing uDirectExposure`);
      assert.equal(agxInsetDecls.length, 1, `${name} should include AGX_INSET once via DIRECT_OUT_GLSL`);
    } else {
      assert.ok(!seenUniforms.has('uDirectOutput'), `${name} must NOT declare uDirectOutput`);
      assert.ok(!seenUniforms.has('uDirectExposure'), `${name} must NOT declare uDirectExposure`);
    }
  }

  return { code, uniforms, seenUniforms };
}

function makeCloud(n) {
  const positions = new Float32Array(n * 3);
  const rgb = new Uint8Array(n * 3);
  for (let i = 0; i < n; i++) {
    positions[i * 3 + 0] = i + 0.1;
    positions[i * 3 + 1] = i * 2 + 0.2;
    positions[i * 3 + 2] = -i - 0.3;
    rgb[i * 3 + 0] = (i * 17) & 255;
    rgb[i * 3 + 1] = (i * 31 + 5) & 255;
    rgb[i * 3 + 2] = (i * 53 + 11) & 255;
  }
  return { positions, rgb };
}

// ---------------------------------------------------------------------------
// 1. sampleStratifiedHomes tests
// ---------------------------------------------------------------------------
test('sampleStratifiedHomes: identity at 100% density when count <= capacity', () => {
  const { positions, rgb } = makeCloud(10);
  const res = sampleStratifiedHomes(positions, rgb, 10, 16, 1.0, [0.5, 0.5, 0.5]);
  assert.equal(res.sourceCount, 10);
  assert.equal(res.activeCount, 10);
  assert.equal(res.homePos.length, 64);
  assert.equal(res.homeCol.length, 64);
  for (let i = 0; i < 10; i++) {
    assert.equal(res.homePos[i * 4 + 0], positions[i * 3 + 0]);
    assert.equal(res.homePos[i * 4 + 1], positions[i * 3 + 1]);
    assert.equal(res.homePos[i * 4 + 2], positions[i * 3 + 2]);
    assert.equal(res.homePos[i * 4 + 3], 1.0);
    assert.equal(res.homeCol[i * 4 + 0], rgb[i * 3 + 0]);
    assert.equal(res.homeCol[i * 4 + 1], rgb[i * 3 + 1]);
    assert.equal(res.homeCol[i * 4 + 2], rgb[i * 3 + 2]);
    assert.equal(res.homeCol[i * 4 + 3], 255);
  }
  // Remaining slots [10..15] are valid sampled source points.
  const validXs = new Set(Array.from({ length: 10 }, (_, i) => positions[i * 3]));
  for (let i = 10; i < 16; i++) {
    assert.equal(res.homePos[i * 4 + 3], 1.0);
    assert.ok(validXs.has(res.homePos[i * 4 + 0]));
    assert.equal(res.homeCol[i * 4 + 3], 255);
  }
});

test('sampleStratifiedHomes: proportional stratified sampling at 50% and 200%', () => {
  const { positions, rgb } = makeCloud(10);

  const half = sampleStratifiedHomes(positions, rgb, 10, 32, 0.5);
  assert.equal(half.activeCount, 5);
  const halfExpected = [1, 3, 5, 7, 9];
  for (let i = 0; i < 5; i++) {
    assert.equal(half.homePos[i * 4], positions[halfExpected[i] * 3]);
    assert.equal(half.homeCol[i * 4], rgb[halfExpected[i] * 3]);
  }

  const dbl = sampleStratifiedHomes(positions, rgb, 10, 32, 2.0);
  assert.equal(dbl.activeCount, 20);
  for (let i = 0; i < 20; i++) {
    const s = Math.floor(i / 2);
    assert.equal(dbl.homePos[i * 4], positions[s * 3]);
    assert.equal(dbl.homeCol[i * 4], rgb[s * 3]);
  }
});

test('sampleStratifiedHomes: capped at capacity and density clamped at 3.0', () => {
  const { positions, rgb } = makeCloud(25);
  const capped1 = sampleStratifiedHomes(positions, rgb, 25, 16, 1.0);
  assert.equal(capped1.activeCount, 16);
  for (let i = 0; i < 16; i++) {
    const s = Math.min(24, Math.floor(((i + 0.5) * 25) / 16));
    assert.equal(capped1.homePos[i * 4], positions[s * 3]);
  }

  const capped2 = sampleStratifiedHomes(positions, rgb, 10, 16, 2.0);
  assert.equal(capped2.activeCount, 16);

  const clamped = sampleStratifiedHomes(positions, rgb, 10, 100, 9.0);
  assert.equal(clamped.activeCount, 30);
});

test('sampleStratifiedHomes: deterministic across calls (including tail slots) and reuses buffers', () => {
  const { positions, rgb } = makeCloud(17);
  const a = sampleStratifiedHomes(positions, rgb, 17, 64, 0.5);
  const outPos = new Float32Array(64 * 4);
  const outCol = new Uint8Array(64 * 4);
  const b = sampleStratifiedHomes(positions, rgb, 17, 64, 0.5, [1, 1, 1], outPos, outCol);
  assert.equal(b.homePos, outPos);
  assert.equal(b.homeCol, outCol);
  assert.deepEqual(a.homePos, b.homePos);
  assert.deepEqual(a.homeCol, b.homeCol);

  // Tail slots should spread across multiple distinct source points, not collapse to 0.
  const tailSet = new Set();
  for (let i = a.activeCount; i < 64; i++) tailSet.add(a.homePos[i * 4]);
  assert.ok(tailSet.size >= 10, `expected diverse tail samples, got ${tailSet.size}`);
});

test('sampleStratifiedHomes: count=0, rgb=null, and non-finite coordinates', () => {
  const { positions } = makeCloud(4);
  const emptyPos = new Float32Array(16).fill(99);
  const emptyCol = new Uint8Array(16).fill(77);
  const empty = sampleStratifiedHomes(positions, null, 0, 4, 1.0, [1, 0, 0], emptyPos, emptyCol);
  assert.equal(empty.activeCount, 0);
  assert.equal(empty.sourceCount, 0);
  assert.ok(empty.homePos.every((v) => v === 0));
  assert.ok(empty.homeCol.every((v) => v === 0));

  const noRgb = sampleStratifiedHomes(positions, null, 4, 8, 1.0, [1.0, 200 / 255, 160 / 255]);
  assert.equal(noRgb.activeCount, 4);
  for (let i = 0; i < 8; i++) {
    assert.equal(noRgb.homeCol[i * 4 + 0], 255);
    assert.equal(noRgb.homeCol[i * 4 + 1], 200);
    assert.equal(noRgb.homeCol[i * 4 + 2], 160);
    assert.equal(noRgb.homeCol[i * 4 + 3], 255);
  }

  const badPos = new Float32Array([1, 2, 3, NaN, 0, 1, 2, Infinity, 0]);
  const bad = sampleStratifiedHomes(badPos, null, 3, 3, 1.0);
  assert.equal(bad.homePos[3], 1.0);
  assert.equal(bad.homePos[7], 0.0);
  assert.equal(bad.homePos[4], 0.0);
  assert.equal(bad.homePos[11], 0.0);
});

// ---------------------------------------------------------------------------
// 2. ParticleField defaults, options, syncSettingsFrom, and mock-GL lifecycle
// ---------------------------------------------------------------------------
test('ParticleField: defaults match ~/crypt and unsupported GL returns false cleanly', () => {
  assert.equal(SUBJECT_PARTICLE_DEFAULTS.lifetime, 1.4);
  assert.equal(SUBJECT_PARTICLE_DEFAULTS.gravity, 0.7);
  assert.equal(SUBJECT_PARTICLE_DEFAULTS.spread, 0.45);
  assert.equal(SUBJECT_PARTICLE_DEFAULTS.flow, 0.0);
  assert.equal(SUBJECT_PARTICLE_DEFAULTS.damping, 0.99);
  assert.equal(SUBJECT_PARTICLE_DEFAULTS.returnHome, 2.0);
  assert.equal(SUBJECT_PARTICLE_DEFAULTS.size, 0.04);
  assert.equal(SUBJECT_PARTICLE_DEFAULTS.repelRadius, 0.18);
  assert.equal(SUBJECT_PARTICLE_DEFAULTS.repelStrength, 6.0);
  assert.equal(SUBJECT_PARTICLE_DEFAULTS.blend, 'additive');

  assert.equal(ENV_PARTICLE_DEFAULTS.lifetime, 3.0);
  assert.equal(ENV_PARTICLE_DEFAULTS.gravity, 0.05);
  assert.equal(ENV_PARTICLE_DEFAULTS.spread, 0.2);
  assert.equal(ENV_PARTICLE_DEFAULTS.damping, 0.995);
  assert.equal(ENV_PARTICLE_DEFAULTS.returnHome, 1.5);
  assert.equal(ENV_PARTICLE_DEFAULTS.size, 0.04);

  const noFloatGl = { getExtension: () => null };
  const pf = new ParticleField(noFloatGl, { textureSize: 8, defaults: SUBJECT_PARTICLE_DEFAULTS });
  assert.equal(pf.isSupported(), false);
  assert.equal(pf.getActiveCount(), 0);
  pf.seedFrom(new Float32Array([0, 1, 0]), null, 1);
  pf.step(0.016, 1.0);
  pf.render({});
  pf.dispose();
  assert.equal(pf.isSupported(), false);
});

test('ParticleField: setOptions clamping and syncSettingsFrom preserves enabled', () => {
  const src = new ParticleField(null, { textureSize: 8, defaults: SUBJECT_PARTICLE_DEFAULTS });
  const dst = new ParticleField(null, { textureSize: 8, defaults: ENV_PARTICLE_DEFAULTS });

  src.setOptions({
    enabled: false,
    density: 5.0,
    gravity: -9.0,
    blend: 'multiply',
    tint: [0.2, 0.4, 0.8],
    lighting: false,
    lightStrength: 2.5,
    returnHome: 4.0,
  });
  src.setOptions({ blend: 'bogus', size: NaN });

  const so = src.getOptions();
  assert.equal(so.density, 3.0);
  assert.equal(so.gravity, -3.0);
  assert.equal(so.blend, 'multiply');
  assert.equal(so.size, 0.04);
  so.tint[0] = 0.99; // ensure clone, not shared reference
  assert.equal(src.getOptions().tint[0], 0.2);

  src.setOptions({ density: 0.0001 });
  assert.equal(src.getOptions().density, 0.01);
  src.setOptions({ density: 1.75 });

  dst.setOptions({ enabled: true });
  dst.syncSettingsFrom(src);
  const do_ = dst.getOptions();
  assert.equal(do_.enabled, true, 'syncSettingsFrom must preserve target enabled');
  assert.equal(do_.density, 1.75);
  assert.equal(do_.gravity, -3.0);
  assert.equal(do_.blend, 'multiply');
  assert.equal(do_.lighting, false);
  assert.equal(do_.lightStrength, 2.5);
  assert.equal(do_.returnHome, 4.0);
  assert.deepEqual(do_.tint, [0.2, 0.4, 0.8]);
});

function createMockGl({ hasFloat = true, hasHalf = false, failRgba32f = false } = {}) {
  let nextId = 1;
  const state = {
    fbo: 'xr_base_fbo',
    viewport: [10, 20, 640, 480],
    enabled: new Set(['DEPTH_TEST', 'SCISSOR_TEST']),
    depthMask: true,
    depthFunc: 'LESS',
    blendSrcRgb: 'ONE',
    blendDstRgb: 'ZERO',
    blendSrcAlpha: 'ONE',
    blendDstAlpha: 'ZERO',
    blendEqRgb: 'FUNC_ADD',
    blendEqAlpha: 'FUNC_ADD',
    draws: [],
    uniformWrites: [],
    blendCalls: [],
    currentProg: null,
    deleted: { tex: 0, fbo: 0, prog: 0, vao: 0 },
    boundTex: null,
    getParamCalls: 0,
    isEnabledCalls: 0,
  };
  const gl = {
    VERTEX_SHADER: 'VS',
    FRAGMENT_SHADER: 'FS',
    COMPILE_STATUS: 'COMPILE_STATUS',
    LINK_STATUS: 'LINK_STATUS',
    ACTIVE_UNIFORMS: 'ACTIVE_UNIFORMS',
    TEXTURE_2D: 'TEXTURE_2D',
    TEXTURE0: 0,
    TEXTURE1: 1,
    TEXTURE2: 2,
    TEXTURE_MIN_FILTER: 'MIN',
    TEXTURE_MAG_FILTER: 'MAG',
    TEXTURE_WRAP_S: 'WS',
    TEXTURE_WRAP_T: 'WT',
    NEAREST: 'NEAREST',
    CLAMP_TO_EDGE: 'CLAMP',
    UNPACK_ALIGNMENT: 'UA',
    UNPACK_FLIP_Y_WEBGL: 'UFY',
    RGBA: 'RGBA',
    RGBA8: 'RGBA8',
    RGBA16F: 'RGBA16F',
    RGBA32F: 'RGBA32F',
    FLOAT: 'FLOAT',
    HALF_FLOAT: 'HALF_FLOAT',
    UNSIGNED_BYTE: 'UNSIGNED_BYTE',
    FRAMEBUFFER: 'FRAMEBUFFER',
    FRAMEBUFFER_BINDING: 'FRAMEBUFFER_BINDING',
    FRAMEBUFFER_COMPLETE: 'COMPLETE',
    COLOR_ATTACHMENT0: 'CA0',
    VIEWPORT: 'VIEWPORT',
    BLEND: 'BLEND',
    DEPTH_TEST: 'DEPTH_TEST',
    DEPTH_FUNC: 'DEPTH_FUNC',
    DEPTH_WRITEMASK: 'DEPTH_WRITEMASK',
    SCISSOR_TEST: 'SCISSOR_TEST',
    CULL_FACE: 'CULL_FACE',
    LESS: 'LESS',
    LEQUAL: 'LEQUAL',
    FUNC_ADD: 'FUNC_ADD',
    ONE: 'ONE',
    ZERO: 'ZERO',
    SRC_ALPHA: 'SRC_ALPHA',
    ONE_MINUS_SRC_ALPHA: 'ONE_MINUS_SRC_ALPHA',
    DST_COLOR: 'DST_COLOR',
    BLEND_SRC_RGB: 'BLEND_SRC_RGB',
    BLEND_DST_RGB: 'BLEND_DST_RGB',
    BLEND_SRC_ALPHA: 'BLEND_SRC_ALPHA',
    BLEND_DST_ALPHA: 'BLEND_DST_ALPHA',
    BLEND_EQUATION_RGB: 'BLEND_EQUATION_RGB',
    BLEND_EQUATION_ALPHA: 'BLEND_EQUATION_ALPHA',
    ALIASED_POINT_SIZE_RANGE: 'APSR',
    TRIANGLES: 'TRIANGLES',
    POINTS: 'POINTS',
    _state: state,
    getExtension(name) {
      if (name === 'EXT_color_buffer_float') return hasFloat ? {} : null;
      if (name === 'EXT_color_buffer_half_float') return hasHalf ? {} : null;
      return null;
    },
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
        for (const u of extractUniforms(stripGlslComments(sh.src))) names.add(u.name);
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
    deleteProgram() { state.deleted.prog++; },
    useProgram(p) { state.currentProg = p; },
    createTexture: () => ({ id: nextId++, internalFormat: null }),
    bindTexture(_t, tex) { state.boundTex = tex; },
    texParameteri() {},
    pixelStorei() {},
    texImage2D(_t, _l, intFmt) { if (state.boundTex) state.boundTex.internalFormat = intFmt; },
    texSubImage2D() {},
    deleteTexture() { state.deleted.tex++; },
    activeTexture() {},
    createFramebuffer: () => ({ id: nextId++, tex: null }),
    bindFramebuffer(_t, fbo) { state.fbo = fbo; },
    framebufferTexture2D(_t, _a, _tt, tex) { if (state.fbo && typeof state.fbo === 'object') state.fbo.tex = tex; },
    checkFramebufferStatus() {
      if (failRgba32f && state.fbo && state.fbo.tex && state.fbo.tex.internalFormat === 'RGBA32F') {
        return 'INCOMPLETE';
      }
      return 'COMPLETE';
    },
    deleteFramebuffer() { state.deleted.fbo++; },
    createVertexArray: () => ({ id: nextId++ }),
    bindVertexArray() {},
    deleteVertexArray() { state.deleted.vao++; },
    viewport(x, y, w, h) { state.viewport = [x, y, w, h]; },
    isEnabled: (cap) => { state.isEnabledCalls++; return state.enabled.has(cap); },
    enable(cap) { state.enabled.add(cap); },
    disable(cap) { state.enabled.delete(cap); },
    depthMask(v) { state.depthMask = v; },
    depthFunc(v) { state.depthFunc = v; },
    blendEquation(eq) { state.blendEqRgb = eq; state.blendEqAlpha = eq; },
    blendEquationSeparate(r, a) { state.blendEqRgb = r; state.blendEqAlpha = a; },
    blendFuncSeparate(sr, dr, sa, da) {
      state.blendSrcRgb = sr; state.blendDstRgb = dr;
      state.blendSrcAlpha = sa; state.blendDstAlpha = da;
      state.blendCalls.push([sr, dr, sa, da]);
    },
    getParameter(k) {
      state.getParamCalls++;
      if (k === 'FRAMEBUFFER_BINDING') return state.fbo;
      if (k === 'VIEWPORT') return [...state.viewport];
      if (k === 'DEPTH_WRITEMASK') return state.depthMask;
      if (k === 'DEPTH_FUNC') return state.depthFunc;
      if (k === 'BLEND_SRC_RGB') return state.blendSrcRgb;
      if (k === 'BLEND_DST_RGB') return state.blendDstRgb;
      if (k === 'BLEND_SRC_ALPHA') return state.blendSrcAlpha;
      if (k === 'BLEND_DST_ALPHA') return state.blendDstAlpha;
      if (k === 'BLEND_EQUATION_RGB') return state.blendEqRgb;
      if (k === 'BLEND_EQUATION_ALPHA') return state.blendEqAlpha;
      if (k === 'APSR') return [1, 128];
      return null;
    },
    uniform1f(loc, v) { state.uniformWrites.push([loc.split(':')[1], v]); },
    uniform1i(loc, v) { state.uniformWrites.push([loc.split(':')[1], v]); },
    uniform3f(loc, x, y, z) { state.uniformWrites.push([loc.split(':')[1], [x, y, z]]); },
    uniformMatrix3fv() {},
    uniformMatrix4fv() {},
    drawArrays(mode, first, count) { state.draws.push({ mode, first, count }); },
  };
  return gl;
}

test('ParticleField: mock-GL lifecycle, RGBA16F fallback, hit consumption, blend modes, state restore', () => {
  const gl = createMockGl({ hasFloat: true, failRgba32f: true });
  const pf = new ParticleField(gl, { textureSize: 8, defaults: SUBJECT_PARTICLE_DEFAULTS });
  assert.equal(pf.isSupported(), true);
  assert.equal(gl._state.fbo, 'xr_base_fbo', 'init must restore bound FBO');

  const { positions, rgb } = makeCloud(20);
  const ctx = {
    gl,
    view: m4Identity(),
    proj: m4Identity(),
    viewProj: m4Identity(),
    captureMat: m4Identity(),
    viewportW: 640,
    viewportH: 480,
    projScale: 500,
    dpr: 1,
    directOutput: true,
    exposure: 1.1,
    lighting: DEFAULT_LIGHTING,
  };

  // Disabled -> no-op.
  pf.seedFrom(positions, rgb, 20);
  assert.equal(pf.getActiveCount(), 20);
  pf.step(0.016, 0.1);
  pf.render(ctx);
  assert.equal(gl._state.draws.length, 0);

  // Enable + hit + repellers -> step runs 3 compute passes, restores XR FBO & viewport, consumes hit.
  pf.setOptions({ enabled: true });
  pf.hit([0, 1, 0], 2.5, 1.2);
  pf.setRepellers([[0.1, 1.0, 0.2], [NaN, 0, 0], [-0.2, 1.0, 0.1]]);
  pf.step(0.016, 0.2);
  assert.equal(gl._state.draws.length, 3);
  assert.equal(gl._state.fbo, 'xr_base_fbo');
  assert.deepEqual(gl._state.viewport, [10, 20, 640, 480]);
  assert.ok(gl._state.enabled.has('SCISSOR_TEST'));
  const hitWrites1 = gl._state.uniformWrites.filter(([k]) => k === 'uHitStrength').map(([, v]) => v);
  const resetWrites1 = gl._state.uniformWrites.filter(([k]) => k === 'uReset').map(([, v]) => v);
  const repelCount1 = gl._state.uniformWrites.filter(([k]) => k === 'uRepelCount').map(([, v]) => v);
  assert.deepEqual(hitWrites1, [2.5]);
  assert.deepEqual(resetWrites1, [1, 1, 1]);
  assert.deepEqual(repelCount1, [2]);

  // Second step: hit and reset are both consumed.
  gl._state.uniformWrites.length = 0;
  pf.setRepellers([]);
  pf.step(0.016, 0.216);
  assert.deepEqual(gl._state.uniformWrites.filter(([k]) => k === 'uHitStrength').map(([, v]) => v), [0]);
  assert.deepEqual(gl._state.uniformWrites.filter(([k]) => k === 'uReset').map(([, v]) => v), [0, 0, 0]);
  assert.deepEqual(gl._state.uniformWrites.filter(([k]) => k === 'uRepelCount').map(([, v]) => v), [0]);

  // Render across all 3 blend modes and verify full GL state restoration.
  for (const [mode, expectedBlend] of [
    ['additive', ['ONE', 'ONE', 'ZERO', 'ONE']],
    ['normal', ['SRC_ALPHA', 'ONE_MINUS_SRC_ALPHA', 'ONE', 'ONE_MINUS_SRC_ALPHA']],
    ['multiply', ['DST_COLOR', 'ZERO', 'ZERO', 'ONE']],
  ]) {
    gl._state.blendCalls.length = 0;
    gl._state.draws.length = 0;
    pf.setOptions({ blend: mode });
    pf.render(ctx);
    assert.deepEqual(gl._state.draws, [{ mode: 'POINTS', first: 0, count: 20 }]);
    assert.deepEqual(gl._state.blendCalls[0], expectedBlend);
    assert.equal(gl._state.depthMask, true);
    assert.equal(gl._state.depthFunc, 'LESS');
    assert.equal(gl._state.enabled.has('BLEND'), false);
    assert.equal(gl._state.blendSrcRgb, 'ONE');
    assert.equal(gl._state.blendDstRgb, 'ZERO');
  }

  // Raising density updates activeCount immediately.
  pf.setOptions({ density: 2.0 });
  assert.equal(pf.getActiveCount(), 40);

  // clear() stops rendering and resets activeCount.
  pf.clear();
  assert.equal(pf.getActiveCount(), 0);
  gl._state.draws.length = 0;
  pf.step(0.016, 0.3);
  pf.render(ctx);
  assert.equal(gl._state.draws.length, 0);

  // dispose() is idempotent and releases all GPU objects.
  pf.dispose();
  const deletedOnce = { ...gl._state.deleted };
  pf.dispose();
  assert.deepEqual(gl._state.deleted, deletedOnce);
  assert.equal(deletedOnce.prog, 4);
  assert.equal(deletedOnce.vao, 1);
  assert.equal(pf.isSupported(), false);
});

// ---------------------------------------------------------------------------
// 3. Static GLSL ES 3.00 lint across shaders.js and particles.js
// ---------------------------------------------------------------------------
test('shaders.js: exact required exports and no POINT_VS/POINT_FS', () => {
  const expected = [
    'SKY_VS', 'SKY_FS',
    'FLOOR_VS', 'FLOOR_FS',
    'PBR_VS', 'PBR_FS',
    'BEAM_PACKET_VS', 'BEAM_PACKET_FS',
    'BEAM_RAY_VS', 'BEAM_RAY_FS',
    'CONE_VS', 'CONE_FS',
    'LINE_VS', 'LINE_FS',
    'FLOOR_CLOUD_VS', 'FLOOR_CLOUD_FS',
    'SPRITE_VS', 'SPRITE_FS',
    'FULLSCREEN_VS',
    'BLOOM_PREFILTER_FS', 'BLOOM_BLUR_FS', 'COMPOSITE_FS',
  ].sort();
  assert.deepEqual(Object.keys(shaders).sort(), expected);
  assert.equal(MAX_SHADER_SENSORS, 8);
});

test('shaders.js: static GLSL ES 3.00 lint on all exported shaders', () => {
  const postFs = new Set(['BLOOM_PREFILTER_FS', 'BLOOM_BLUR_FS', 'COMPOSITE_FS']);
  for (const [name, src] of Object.entries(shaders)) {
    const isVs = name.endsWith('_VS');
    const isFs = name.endsWith('_FS');
    assert.ok(isVs || isFs, `unexpected shader export name ${name}`);
    lintGlsl(name, src, {
      stage: isVs ? 'vs' : 'fs',
      expectDirectOut: isFs && !postFs.has(name),
      maxVsSamplers: 1,
    });
  }

  // COMPOSITE_FS uses AGX_GLSL once and declares uVignette.
  const compCode = stripGlslComments(shaders.COMPOSITE_FS);
  assert.equal((compCode.match(/\bconst\s+mat3\s+AGX_INSET\b/g) || []).length, 1);
  assert.ok(/\buniform\s+float\s+uVignette\s*;/.test(compCode));

  // shaders.js source file itself must not redefine AGX_INSET.
  const rawShaders = fs.readFileSync(path.join(repoRoot, 'web/js/engine/shaders.js'), 'utf8');
  assert.ok(!rawShaders.includes('AGX_INSET'), 'shaders.js must reuse AGX_GLSL instead of defining AGX_INSET');
  assert.ok(!rawShaders.includes('\u2014'), 'shaders.js must not contain Unicode em-dashes');
});

test('shaders.js: FLOOR_FS uses MAX_SHADER_SENSORS=8 arrays and no hardcoded 3-sensor uniforms', () => {
  const code = stripGlslComments(shaders.FLOOR_FS);
  const uniforms = extractUniforms(code);
  const byName = new Map(uniforms.map((u) => [u.name, u]));

  assert.equal(byName.get('uSensorCount')?.type, 'int');
  for (const [name, type, size] of [
    ['uSensorPos', 'vec3', '8'],
    ['uSensorCol', 'vec3', '8'],
    ['uSensorActive', 'float', '8'],
    ['uSensorBounce', 'vec3', '8'],
    ['uTripodCenter', 'vec2', '8'],
    ['uSensorHasTripod', 'float', '8'],
    ['uTripodFeet', 'vec2', '24'],
  ]) {
    const u = byName.get(name);
    assert.ok(u, `FLOOR_FS missing uniform ${name}`);
    assert.equal(u.type, type, `FLOOR_FS ${name} type`);
    assert.equal(u.arraySize, size, `FLOOR_FS ${name} array size`);
  }
  assert.equal(byName.get('uShowGrid')?.type, 'float');
  assert.ok(!/\buCam[012](Pos|Col)\b/.test(code), 'FLOOR_FS retains hardcoded uCam0/1/2 uniform');
  assert.ok(!/\buBounce[012]\b/.test(code), 'FLOOR_FS retains hardcoded uBounce0/1/2 uniform');
  assert.ok(!/\buTripodC[012]\b/.test(code), 'FLOOR_FS retains hardcoded uTripodC0/1/2 uniform');
  assert.ok(!/\buTFoot\d\b/.test(code), 'FLOOR_FS retains hardcoded uTFoot uniform');
  assert.ok(!/uniform\s+\w+\s+\w+\s*\[\s*3\s*\]/.test(code), 'FLOOR_FS has [3] uniform array');

  // Shared lighting hooks in SKY_FS, FLOOR_FS, PBR_FS.
  assert.ok(shaders.SKY_FS.includes('evalRoomFactor()'));
  assert.ok(shaders.FLOOR_FS.includes('evalRoomFactor()'));
  assert.ok(shaders.FLOOR_FS.includes('evalSpotAndFlash('));
  assert.ok(shaders.PBR_FS.includes('evalRoomFactor()'));
  assert.ok(shaders.PBR_FS.includes('evalSpotAndFlash('));

  // BEAM_PACKET_VS and BEAM_RAY_VS launch from uSensorOrigin.
  assert.ok(shaders.BEAM_PACKET_VS.includes('mix(uSensorOrigin, pWorld, s)'));
  assert.ok(shaders.BEAM_RAY_VS.includes('vec3 p0 = uSensorOrigin;'));
  assert.ok(shaders.BEAM_RAY_VS.includes('mix(uSensorOrigin, pWorld, endT)'));

  // Direct output encoding choice: scene vs additive.
  for (const name of ['SKY_FS', 'FLOOR_FS', 'PBR_FS', 'LINE_FS']) {
    const body = shaders[name].slice(shaders[name].indexOf('void main()'));
    assert.ok(body.includes('encodeSceneColor('), `${name} must call encodeSceneColor`);
  }
  for (const name of ['BEAM_PACKET_FS', 'BEAM_RAY_FS', 'CONE_FS', 'FLOOR_CLOUD_FS']) {
    const body = shaders[name].slice(shaders[name].indexOf('void main()'));
    assert.ok(body.includes('encodeAdditiveColor('), `${name} must call encodeAdditiveColor`);
  }
  const spriteBody = shaders.SPRITE_FS.slice(shaders.SPRITE_FS.indexOf('void main()'));
  assert.ok(spriteBody.includes('encodeAdditiveColor('), 'SPRITE_FS must call encodeAdditiveColor for dust/glint');
  assert.ok(spriteBody.includes('encodeSceneColor('), 'SPRITE_FS must call encodeSceneColor for joints');
});

test('particles.js: static GLSL ES 3.00 lint on all exported shaders', () => {
  lintGlsl('PARTICLE_POSITION_FS', PARTICLE_POSITION_FS, { stage: 'fs', expectDirectOut: false });
  lintGlsl('PARTICLE_VELOCITY_FS', PARTICLE_VELOCITY_FS, { stage: 'fs', expectDirectOut: false });
  lintGlsl('PARTICLE_COLOR_FS', PARTICLE_COLOR_FS, { stage: 'fs', expectDirectOut: false });
  lintGlsl('PARTICLE_RENDER_VS', PARTICLE_RENDER_VS, { stage: 'vs', expectDirectOut: false, maxVsSamplers: 2 });
  lintGlsl('PARTICLE_RENDER_FS', PARTICLE_RENDER_FS, { stage: 'fs', expectDirectOut: true });

  // Ensure every exported *_VS / *_FS string in particles.js was covered.
  const shaderExports = Object.keys(particles).filter((k) => k.endsWith('_VS') || k.endsWith('_FS')).sort();
  assert.deepEqual(shaderExports, [
    'PARTICLE_COLOR_FS',
    'PARTICLE_POSITION_FS',
    'PARTICLE_RENDER_FS',
    'PARTICLE_RENDER_VS',
    'PARTICLE_VELOCITY_FS',
  ]);

  // sRGB decoded once at birth (PARTICLE_COLOR_FS), not again in PARTICLE_RENDER_FS.
  const colMain = PARTICLE_COLOR_FS.slice(PARTICLE_COLOR_FS.indexOf('void main()'));
  const renMain = PARTICLE_RENDER_FS.slice(PARTICLE_RENDER_FS.indexOf('void main()'));
  assert.ok(colMain.includes('srgbToLinear('), 'PARTICLE_COLOR_FS must decode sRGB at birth');
  assert.ok(!renMain.includes('srgbToLinear('), 'PARTICLE_RENDER_FS must not double-decode sRGB');

  // Verify gl_VertexID indexing in PARTICLE_RENDER_VS (no vertex attributes).
  const vsCode = stripGlslComments(PARTICLE_RENDER_VS);
  assert.ok(vsCode.includes('gl_VertexID'));
  assert.equal(extractTopLevelIo(vsCode, 'in').length, 0);

  const rawParticles = fs.readFileSync(path.join(repoRoot, 'web/js/engine/particles.js'), 'utf8');
  assert.ok(!rawParticles.includes('AGX_INSET'), 'particles.js must not redefine AGX_INSET');
  assert.ok(!rawParticles.includes('\u2014'), 'particles.js must not contain Unicode em-dashes');
});

test('VS/FS program pairs have matching interpolated interfaces', () => {
  const pairs = [
    ['sky', shaders.SKY_VS, shaders.SKY_FS],
    ['floor', shaders.FLOOR_VS, shaders.FLOOR_FS],
    ['pbr', shaders.PBR_VS, shaders.PBR_FS],
    ['beamPacket', shaders.BEAM_PACKET_VS, shaders.BEAM_PACKET_FS],
    ['beamRay', shaders.BEAM_RAY_VS, shaders.BEAM_RAY_FS],
    ['cone', shaders.CONE_VS, shaders.CONE_FS],
    ['line', shaders.LINE_VS, shaders.LINE_FS],
    ['floorCloud', shaders.FLOOR_CLOUD_VS, shaders.FLOOR_CLOUD_FS],
    ['sprite', shaders.SPRITE_VS, shaders.SPRITE_FS],
    ['bloomPrefilter', shaders.FULLSCREEN_VS, shaders.BLOOM_PREFILTER_FS],
    ['bloomBlur', shaders.FULLSCREEN_VS, shaders.BLOOM_BLUR_FS],
    ['composite', shaders.FULLSCREEN_VS, shaders.COMPOSITE_FS],
    ['particlePos', shaders.FULLSCREEN_VS, PARTICLE_POSITION_FS],
    ['particleVel', shaders.FULLSCREEN_VS, PARTICLE_VELOCITY_FS],
    ['particleCol', shaders.FULLSCREEN_VS, PARTICLE_COLOR_FS],
    ['particleRender', PARTICLE_RENDER_VS, PARTICLE_RENDER_FS],
  ];
  for (const [label, vs, fsSrc] of pairs) {
    const outs = new Map(extractTopLevelIo(stripGlslComments(vs), 'out').map((x) => [x.name, x.type]));
    const ins = extractTopLevelIo(stripGlslComments(fsSrc), 'in');
    for (const inp of ins) {
      assert.equal(outs.get(inp.name), inp.type, `${label}: FS in '${inp.type} ${inp.name}' missing/mismatched in VS`);
    }
    // Check shared uniforms between VS and FS agree on type and array size.
    const vsU = new Map(extractUniforms(stripGlslComments(vs)).map((u) => [u.name, u]));
    for (const fu of extractUniforms(stripGlslComments(fsSrc))) {
      const vu = vsU.get(fu.name);
      if (vu) {
        assert.equal(vu.type, fu.type, `${label}: uniform '${fu.name}' type mismatch across VS/FS`);
        assert.equal(vu.arraySize, fu.arraySize, `${label}: uniform '${fu.name}' array size mismatch across VS/FS`);
      }
    }
  }
});

test('Phase 1: Early-Z SKY_VS, pre-baked uBasaltTex FLOOR_FS, zero GL readbacks in ParticleField.render', () => {
  assert.ok(shaders.SKY_VS.includes('vec4(pos, 1.0, 1.0)'), 'SKY_VS must emit z=1.0 for Early-Z culling');
  assert.ok(shaders.FLOOR_FS.includes('uniform sampler2D uBasaltTex'), 'FLOOR_FS must sample pre-baked basalt texture');
  assert.ok(!shaders.FLOOR_FS.includes('basaltGrain('), 'FLOOR_FS must not compute procedural 48-hash basaltGrain');

  const gl = createMockGl({ hasFloat: true });
  const pf = new ParticleField(gl, { textureSize: 8, defaults: SUBJECT_PARTICLE_DEFAULTS });
  pf.setOptions({ enabled: true });
  const { positions, rgb } = makeCloud(20);
  pf.seedFrom(positions, rgb, 20);
  const ctx = {
    gl,
    viewProj: new Float32Array(16),
    camPos: [0, 1.5, 3],
    viewportW: 800,
    viewportH: 600,
    projScale: 400,
    dpr: 1,
    captureMat: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
    directOutput: false,
    exposure: 1.0,
    lighting: null,
  };
  gl._state.getParamCalls = 0;
  gl._state.isEnabledCalls = 0;
  pf.render(ctx);
  assert.equal(gl._state.getParamCalls, 0, 'ParticleField.render must issue 0 gl.getParameter readbacks');
  assert.equal(gl._state.isEnabledCalls, 0, 'ParticleField.render must issue 0 gl.isEnabled readbacks');
  pf.dispose();
});

console.log(`\nAll ${passed} tests passed.`);
