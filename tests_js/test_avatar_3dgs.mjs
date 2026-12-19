// Node v22 unit, GLSL ES 3.00 static lint, mock-WebGL2, and Python cross-check
// test suite for the Crypt 3DGS rigged human avatar renderer stack:
//   - web/js/protocol/cpg.js
//   - web/js/engine/avatar_rig.js
//   - web/js/engine/renderers/avatar_sort_worker.js
//   - web/js/engine/renderers/avatar_3dgs.js
//
// Run:
//   node tests_js/test_avatar_3dgs.mjs

import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import * as math3d from '../web/js/engine/math3d.js';
import * as shaderCommon from '../web/js/engine/shader_common.js';
import { disposeCachedRendererPrograms } from '../web/js/engine/renderers/frame_geom.js';
import {
  CPG1_FLAG_HAS_NORMALS,
  CPG1_FLAG_HAS_RIG,
  CPG1_HEADER_BYTES,
  CPG1_MAGIC,
  CPG1_RECORD_STRIDE,
  CPG1_VERSION,
  encodeCpg1,
  parseCpg1,
} from '../web/js/protocol/cpg.js';
import {
  BONE_NAMES,
  BONE_PARENTS,
  DEFAULT_MIN_CONF,
  DEFAULT_REST_JOINTS,
  NUM_BONES,
  buildBoneFrames,
  computeSkinningMatrices,
  createPoseSmoother,
  hasTorsoAnchor,
  normalizeJoints,
  shortestArcRotation,
} from '../web/js/engine/avatar_rig.js';
import {
  AvatarSortClient,
  computeViewRowZ,
  createSortScratch,
  createSortWorkerHandler,
  sortGaussiansByDepth,
} from '../web/js/engine/renderers/avatar_sort_worker.js';
import {
  AVATAR_3DGS_FS,
  AVATAR_3DGS_VS,
  AVATAR_TEX_WIDTH,
  Avatar3DGSRenderer,
  DEFAULT_HYBRID_DEPTH_BIAS_M,
  MAX_AVATAR_BONES,
  packAvatarTextures,
  projectGaussianEwa2D,
} from '../web/js/engine/renderers/avatar_3dgs.js';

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
  assert.ok(
    Number.isFinite(a) && Number.isFinite(b) && Math.abs(a - b) <= eps,
    `${msg} expected ${a} ~= ${b} (diff=${Math.abs(a - b)}, eps=${eps})`
  );
}

function approxVec(a, b, eps = 1e-5, msg = '') {
  assert.equal(a.length, b.length, `${msg} length mismatch`);
  for (let i = 0; i < a.length; i++) {
    approx(a[i], b[i], eps, `${msg}[${i}]`);
  }
}

function makeAsymmetricPerspective(left, right, bottom, top, near, far) {
  // Standard OpenGL / WebXR off-center frustum projection matrix (column-major).
  const out = new Float32Array(16);
  const rl = right - left;
  const tb = top - bottom;
  const nf = near - far;
  out[0] = (2 * near) / rl;
  out[5] = (2 * near) / tb;
  out[8] = (right + left) / rl;
  out[9] = (top + bottom) / tb;
  out[10] = (far + near) / nf;
  out[11] = -1;
  out[14] = (2 * far * near) / nf;
  return out;
}

function makeSampleAvatar(count = 5, opts = {}) {
  const restBones = opts.restBones !== undefined
    ? opts.restBones
    : buildBoneFrames(DEFAULT_REST_JOINTS);
  const numBones = opts.numBones !== undefined ? opts.numBones : (restBones ? restBones.length : 0);
  const positions = new Float32Array(count * 3);
  const scales = new Float32Array(count * 3);
  const quats = new Float32Array(count * 4);
  const rgba = new Uint8Array(count * 4);
  const boneIdx = new Uint8Array(count * 4);
  const boneWeights = new Uint8Array(count * 4);
  const normals = new Int8Array(count * 3);
  const confidence = new Uint8Array(count);

  for (let i = 0; i < count; i++) {
    const i3 = i * 3;
    const i4 = i * 4;
    positions[i3] = (i - count * 0.5) * 0.05;
    positions[i3 + 1] = 0.2 + (i % 17) * 0.08;
    positions[i3 + 2] = ((i * 7) % 11) * 0.03 - 0.15;

    scales[i3] = 0.012 + (i % 3) * 0.002;
    scales[i3 + 1] = 0.008 + (i % 5) * 0.001;
    scales[i3 + 2] = 0.002;

    const ang = i * 0.37;
    const q = math3d.quatNormalize([Math.sin(ang) * 0.3, Math.cos(ang) * 0.4, 0.2, 0.85]);
    quats[i4] = q[0];
    quats[i4 + 1] = q[1];
    quats[i4 + 2] = q[2];
    quats[i4 + 3] = q[3];

    rgba[i4] = (40 + i * 31) & 255;
    rgba[i4 + 1] = (90 + i * 17) & 255;
    rgba[i4 + 2] = (150 + i * 53) & 255;
    rgba[i4 + 3] = 200 + (i % 55);

    if (numBones > 0) {
      boneIdx[i4] = i % numBones;
      boneIdx[i4 + 1] = (i + 1) % numBones;
      boneIdx[i4 + 2] = (i + 2) % numBones;
      boneIdx[i4 + 3] = 0;
      boneWeights[i4] = 180;
      boneWeights[i4 + 1] = 55;
      boneWeights[i4 + 2] = 20;
      boneWeights[i4 + 3] = 0;
    } else {
      boneWeights[i4] = 255;
    }

    const rawN = i === 0
      ? [-1, 0, 0]
      : math3d.v3Norm([((i * 23) % 100) - 50, -((i * 19) % 100) + 30, 60]);
    normals[i3] = Math.round(rawN[0] * 127);
    normals[i3 + 1] = Math.round(rawN[1] * 127);
    normals[i3 + 2] = Math.round(rawN[2] * 127);
    confidence[i] = (i * 41 + 10) & 255;
  }

  const meta = {
    id: 'test-avatar',
    name: opts.name ?? 'Test Avatar',
    tier: 'high',
    backend: 'canonical-pca',
    created_at: '2026-12-19T00:00:00Z',
    source_take: 'synth-turnaround-3cam',
    bone_names: numBones === NUM_BONES ? Array.from(BONE_NAMES) : [],
    bone_parents: numBones === NUM_BONES ? Array.from(BONE_PARENTS) : [],
    rest_joints: DEFAULT_REST_JOINTS,
    rest_bones: restBones || [],
    bounds: { min: [-0.4, 0.0, -0.2], max: [0.4, 1.75, 0.2] },
    metrics: { voxel_m: 0.01 },
    ...(opts.extraMeta || {}),
  };

  return {
    meta,
    count,
    numBones,
    positions,
    scales,
    quats,
    rgba,
    boneIdx,
    boneWeights,
    normals,
    confidence,
  };
}

function createMockGl({ maxTexSize = 4096 } = {}) {
  let nextId = 1;
  const enabled = new Set();
  const livePrograms = new Set();
  const liveTextures = new Set();
  const liveBuffers = new Set();
  const liveVaos = new Set();
  const texParams = new Map();

  const state = {
    fbo: null,
    depthMask: true,
    depthFunc: 0x0201,
    cullMode: 0x0405,
    frontFace: 0x0901,
    blendEq: 0x8006,
    srcRgb: 1,
    dstRgb: 0,
    srcAlpha: 1,
    dstAlpha: 0,
    vao: null,
    arrayBuf: null,
    activeTex: 0,
    boundTexByUnit: new Map(),
    texImage2DCalls: [],
    bufferDataCalls: [],
    bufferSubDataCalls: [],
    attribPointers: [],
    attribIPointers: [],
    attribDivisors: [],
    extensionCalls: [],
    getParamCalls: 0,
    isEnabledCalls: 0,
    programsCreated: 0,
    uniforms: new Map(),
    draws: [],
    liveTextures,
    liveBuffers,
    liveVaos,
    livePrograms,
    texParams,
  };

  const gl = {
    VERTEX_SHADER: 0x8b31,
    FRAGMENT_SHADER: 0x8b30,
    COMPILE_STATUS: 0x8b81,
    LINK_STATUS: 0x8b82,
    ACTIVE_UNIFORMS: 0x8b86,
    ARRAY_BUFFER: 0x8892,
    STATIC_DRAW: 0x88e4,
    DYNAMIC_DRAW: 0x88e8,
    TEXTURE_2D: 0x0de1,
    TEXTURE0: 0x84c0,
    TEXTURE1: 0x84c1,
    TEXTURE2: 0x84c2,
    TEXTURE3: 0x84c3,
    TEXTURE_MIN_FILTER: 0x2801,
    TEXTURE_MAG_FILTER: 0x2800,
    TEXTURE_WRAP_S: 0x2802,
    TEXTURE_WRAP_T: 0x2803,
    NEAREST: 0x2600,
    LINEAR: 0x2601,
    CLAMP_TO_EDGE: 0x812f,
    UNPACK_ALIGNMENT: 0x0cf5,
    UNPACK_FLIP_Y_WEBGL: 0x9240,
    UNPACK_PREMULTIPLY_ALPHA_WEBGL: 0x9241,
    RGBA: 0x1908,
    RGBA8: 0x8058,
    RGBA32F: 0x8814,
    RGBA32UI: 0x8d70,
    RGBA_INTEGER: 0x8d99,
    FLOAT: 0x1406,
    UNSIGNED_BYTE: 0x1401,
    UNSIGNED_INT: 0x1405,
    FRAMEBUFFER: 0x8d40,
    BLEND: 0x0be2,
    DEPTH_TEST: 0x0b71,
    CULL_FACE: 0x0b44,
    BACK: 0x0405,
    CCW: 0x0901,
    LESS: 0x0201,
    LEQUAL: 0x0203,
    FUNC_ADD: 0x8006,
    ZERO: 0,
    ONE: 1,
    SRC_ALPHA: 0x0302,
    ONE_MINUS_SRC_ALPHA: 0x0303,
    MAX_TEXTURE_SIZE: 0x0d33,
    TRIANGLE_STRIP: 5,

    _state: state,
    isContextLost() { return false; },
    getExtension(name) {
      state.extensionCalls.push(name);
      return null;
    },
    createShader(type) { return { id: nextId++, type, src: '' }; },
    shaderSource(sh, src) { sh.src = src; },
    compileShader() {},
    getShaderParameter() { return true; },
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
        const clean = sh.src.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/[^\n]*/g, '');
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

    createBuffer() {
      const b = { id: nextId++ };
      liveBuffers.add(b);
      return b;
    },
    bindBuffer(_t, b) { state.arrayBuf = b; },
    bufferData(_t, sizeOrData, usage) {
      state.bufferDataCalls.push({
        bufId: state.arrayBuf ? state.arrayBuf.id : null,
        bytes: typeof sizeOrData === 'number' ? sizeOrData : sizeOrData.byteLength,
        usage,
      });
    },
    bufferSubData(_t, offset, data) {
      state.bufferSubDataCalls.push({
        bufId: state.arrayBuf ? state.arrayBuf.id : null,
        offset,
        copy: data instanceof Uint32Array ? new Uint32Array(data) : null,
        bytes: data.byteLength,
      });
    },
    deleteBuffer(b) { liveBuffers.delete(b); },

    createVertexArray() {
      const v = { id: nextId++, enabled: new Set() };
      liveVaos.add(v);
      return v;
    },
    bindVertexArray(v) { state.vao = v; },
    deleteVertexArray(v) { liveVaos.delete(v); },
    enableVertexAttribArray(loc) { if (state.vao) state.vao.enabled.add(loc); },
    disableVertexAttribArray(loc) { if (state.vao) state.vao.enabled.delete(loc); },
    vertexAttribPointer(loc, size, type, norm, stride, offset) {
      state.attribPointers.push({ loc, size, type, norm, stride, offset });
    },
    vertexAttribIPointer(loc, size, type, stride, offset) {
      state.attribIPointers.push({ loc, size, type, stride, offset });
    },
    vertexAttribDivisor(loc, div) {
      state.attribDivisors.push({ loc, div });
    },

    createTexture() {
      const t = { id: nextId++ };
      liveTextures.add(t);
      texParams.set(t.id, new Map());
      return t;
    },
    deleteTexture(t) { liveTextures.delete(t); },
    activeTexture(u) { state.activeTex = u - gl.TEXTURE0; },
    bindTexture(_t, tex) { state.boundTexByUnit.set(state.activeTex, tex); },
    texParameteri(_t, pname, param) {
      const tex = state.boundTexByUnit.get(state.activeTex);
      if (tex && texParams.has(tex.id)) texParams.get(tex.id).set(pname, param);
    },
    pixelStorei() {},
    texImage2D(_t, _l, internalFormat, w, h, _b, format, type, data) {
      const tex = state.boundTexByUnit.get(state.activeTex);
      state.texImage2DCalls.push({
        texId: tex ? tex.id : null,
        internalFormat,
        w,
        h,
        format,
        type,
        byteLength: data ? data.byteLength : 0,
      });
    },

    bindFramebuffer(_t, fbo) { state.fbo = fbo; },
    enable(cap) { enabled.add(cap); },
    disable(cap) { enabled.delete(cap); },
    isEnabled(cap) { state.isEnabledCalls++; return enabled.has(cap); },
    depthMask(v) { state.depthMask = Boolean(v); },
    depthFunc(f) { state.depthFunc = f; },
    cullFace(m) { state.cullMode = m; },
    frontFace(f) { state.frontFace = f; },
    blendEquation(eq) { state.blendEq = eq; },
    blendFunc(s, d) { state.srcRgb = s; state.dstRgb = d; state.srcAlpha = s; state.dstAlpha = d; },
    blendFuncSeparate(sr, dr, sa, da) {
      state.srcRgb = sr; state.dstRgb = dr; state.srcAlpha = sa; state.dstAlpha = da;
    },
    getParameter(pname) {
      state.getParamCalls++;
      if (pname === gl.MAX_TEXTURE_SIZE) return maxTexSize;
      return 0;
    },

    uniform1i(loc, v) { state.uniforms.set(loc.name, v); },
    uniform1f(loc, v) { state.uniforms.set(loc.name, v); },
    uniform2f(loc, x, y) { state.uniforms.set(loc.name, [x, y]); },
    uniform3f(loc, x, y, z) { state.uniforms.set(loc.name, [x, y, z]); },
    uniformMatrix4fv(loc, _tr, arr) { state.uniforms.set(loc.name, new Float32Array(arr)); },

    drawArraysInstanced(mode, first, count, instanceCount) {
      state.draws.push({
        mode,
        first,
        count,
        instanceCount,
        fbo: state.fbo,
        depthTest: enabled.has(gl.DEPTH_TEST),
        depthFunc: state.depthFunc,
        depthMask: state.depthMask,
        cullFace: enabled.has(gl.CULL_FACE),
        blend: enabled.has(gl.BLEND),
        srcRgb: state.srcRgb,
        dstRgb: state.dstRgb,
        srcAlpha: state.srcAlpha,
        dstAlpha: state.dstAlpha,
        boundUnits: [0, 1, 2, 3].map((u) => Boolean(state.boundTexByUnit.get(u))),
        uDepthBiasM: state.uniforms.get('uDepthBiasM'),
        uColorMode: state.uniforms.get('uColorMode'),
        uApplyLighting: state.uniforms.get('uApplyLighting'),
        uDirectOutput: state.uniforms.get('uDirectOutput'),
        uDirectExposure: state.uniforms.get('uDirectExposure'),
        uOpacity: state.uniforms.get('uOpacity'),
        uSplatScale: state.uniforms.get('uSplatScale'),
      });
    },
  };
  return gl;
}

function makeRenderCtx(gl, overrides = {}) {
  const camPos = overrides.camPos || [0, 1.2, 3.0];
  const view = overrides.view || math3d.m4LookAt(camPos, [0, 0.9, 0], [0, 1, 0]);
  const proj = overrides.proj || math3d.m4Perspective((44 * Math.PI) / 180, 1280 / 800, 0.04, 60);
  return {
    gl,
    view,
    proj,
    viewProj: math3d.m4Mul(proj, view),
    camPos,
    viewportW: 1280,
    viewportH: 800,
    projScale: 800 * 0.5 * proj[5],
    dpr: 1,
    time: 1.5,
    dt: 1 / 60,
    captureMat: math3d.m4Identity(),
    directOutput: false,
    exposure: 1.0,
    lighting: shaderCommon.DEFAULT_LIGHTING,
    isXr: false,
    ...overrides,
  };
}

// ---------------------------------------------------------------------------
// 1. Static hygiene & GLSL ES 3.00 lint
// ---------------------------------------------------------------------------
function stripGlslComments(src) {
  return src.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/[^\n]*/g, '');
}

function checkBalanced(src, label) {
  for (const [open, close] of [['{', '}'], ['(', ')'], ['[', ']']]) {
    let depth = 0;
    for (let i = 0; i < src.length; i++) {
      if (src[i] === open) depth++;
      else if (src[i] === close) {
        depth--;
        assert.ok(depth >= 0, `${label}: unmatched '${close}' at ${i}`);
      }
    }
    assert.equal(depth, 0, `${label}: unbalanced '${open}'/'${close}'`);
  }
}

function extractTopLevelDecls(clean, qualifier) {
  let depth = 0;
  let top = '';
  for (let i = 0; i < clean.length; i++) {
    const ch = clean[i];
    if (ch === '{' || ch === '(') depth++;
    else if (ch === '}' || ch === ')') depth--;
    else if (depth === 0) top += ch;
  }
  const re = new RegExp(
    `\\b${qualifier}\\s+(?:(?:highp|mediump|lowp|flat|smooth)\\s+)*(\\w+)\\s+(\\w+)(\\s*\\[[^\\]]+\\])?\\s*;`,
    'g'
  );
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

await test('Static hygiene: zero em-dashes, zero protocol/ imports in engine, zero removed polish symbols', () => {
  const owned = [
    'web/js/protocol/cpg.js',
    'web/js/engine/avatar_rig.js',
    'web/js/engine/renderers/avatar_sort_worker.js',
    'web/js/engine/renderers/avatar_3dgs.js',
    'tests_js/test_avatar_3dgs.mjs',
  ];
  const engineFiles = new Set([
    'web/js/engine/avatar_rig.js',
    'web/js/engine/renderers/avatar_sort_worker.js',
    'web/js/engine/renderers/avatar_3dgs.js',
  ]);
  // Constructed via concatenation so repo-wide removal greps stay clean.
  const forbiddenPolish = [
    'STUDIO_' + 'RELIGHT',
    'SURFACE_' + 'POLISH',
    'polish' + 'Boost',
    'bindStudio' + 'Relight',
  ];

  for (const rel of owned) {
    const txt = fs.readFileSync(path.join(REPO_ROOT, rel), 'utf8');
    assert.equal(txt.includes('\u2014'), false, `${rel}: contains Unicode em-dash`);
    if (rel !== 'tests_js/test_avatar_3dgs.mjs') {
      for (const tok of forbiddenPolish) {
        assert.equal(txt.includes(tok), false, `${rel}: references removed symbol ${tok}`);
      }
    }
    if (engineFiles.has(rel)) {
      assert.equal(/from\s+['"][^'"]*protocol\//.test(txt), false, `${rel}: imports from protocol/`);
    }
  }
});

await test('GLSL ES 3.00 static lint: AVATAR_3DGS_VS and AVATAR_3DGS_FS', () => {
  const glsl100Re = /\b(attribute|varying|gl_FragColor|gl_FragData|texture2D|textureCube)\b/;
  const fnRe = /\b(?:void|bool|int|uint|float|vec[234]|ivec[234]|uvec[234]|bvec[234]|mat[234])\s+(\w+)\s*\(([^)]*)\)\s*\{/g;

  for (const [name, src, stage] of [
    ['AVATAR_3DGS_VS', AVATAR_3DGS_VS, 'vs'],
    ['AVATAR_3DGS_FS', AVATAR_3DGS_FS, 'fs'],
  ]) {
    assert.ok(src.startsWith('#version 300 es\n'), `${name}: must start with #version 300 es`);
    const clean = stripGlslComments(src);
    assert.ok(clean.includes('precision highp float;'), `${name}: missing highp float`);
    assert.ok(clean.includes('precision highp int;'), `${name}: missing highp int`);
    assert.ok(clean.includes('precision highp sampler2D;'), `${name}: missing highp sampler2D`);
    assert.ok(/\bvoid\s+main\s*\(\s*\)/.test(clean), `${name}: missing main()`);
    assert.ok(!glsl100Re.test(clean), `${name}: contains GLSL 100 keyword`);
    assert.ok(!clean.includes('gl_PointSize'), `${name}: must NOT use gl_PointSize`);
    checkBalanced(clean, name);

    const agxCount = (clean.match(/\bconst\s+mat3\s+AGX_INSET\b/g) || []).length;
    assert.ok(agxCount <= 1, `${name}: duplicate AGX_INSET (${agxCount})`);

    const fnNames = new Set();
    fnRe.lastIndex = 0;
    let m;
    while ((m = fnRe.exec(clean)) !== null) {
      assert.ok(!fnNames.has(m[1]), `${name}: duplicate function ${m[1]}`);
      fnNames.add(m[1]);
      assert.ok(!/\[[^\]]*\]/.test(m[2]), `${name}: fixed-size array param in ${m[1]}`);
    }

    const uniforms = extractTopLevelDecls(clean, 'uniform');
    if (stage === 'vs') {
      assert.ok(clean.includes('precision highp usampler2D;'), 'VS missing highp usampler2D');
      assert.ok(clean.includes('texelFetch('), 'VS must read attributes via texelFetch');
      assert.ok(!/\btexture\s*\(/.test(clean), 'VS must not use filtered texture()');
      assert.equal(uniforms.get('uBoneMats'), `mat4[${MAX_AVATAR_BONES}]`);
      let samplers = 0;
      for (const t of uniforms.values()) if (t.includes('sampler')) samplers++;
      assert.equal(samplers, 4, 'VS uses exactly 4 data-texture samplers (<= 16)');
      const outs = extractTopLevelDecls(clean, 'out');
      assert.ok(outs.size <= 6, `VS varying count ${outs.size} > 6`);
    } else {
      const outs = extractTopLevelDecls(clean, 'out');
      assert.equal(outs.get('fragColor'), 'vec4');
      assert.ok(clean.includes('srgbToLinear('), 'FS must decode sRGB via srgbToLinear');
      assert.ok(clean.includes('applyCaptureLighting('), 'FS must support applyCaptureLighting');
      assert.ok(clean.includes('encodeSceneColor(col)'), 'FS must encode before premultiply');
      assert.ok(clean.includes('vec4(encoded * a, a)'), 'FS must output premultiplied alpha');
      assert.ok(clean.includes('exp(-4.5 * r2)'), 'FS must evaluate 3-sigma Gaussian exp(-4.5 * r2)');
    }
  }

  const vc = stripGlslComments(AVATAR_3DGS_VS);
  const fc = stripGlslComments(AVATAR_3DGS_FS);
  const vOuts = extractTopLevelDecls(vc, 'out');
  const fIns = extractTopLevelDecls(fc, 'in');
  for (const [k, t] of fIns) {
    assert.equal(vOuts.get(k), t, `varying '${k}' mismatch: VS=${vOuts.get(k)} FS=${t}`);
  }
  const vUni = extractTopLevelDecls(vc, 'uniform');
  const fUni = extractTopLevelDecls(fc, 'uniform');
  for (const [k, t] of fUni) {
    if (vUni.has(k)) {
      assert.equal(vUni.get(k), t, `shared uniform '${k}' mismatch`);
    }
  }
});

// ---------------------------------------------------------------------------
// 2. CPG1 parser & encoder
// ---------------------------------------------------------------------------
await test('CPG1: constants, roundtrip across all 4 meta paddings, UTF-8, unaligned view, count=0, float normals', () => {
  assert.equal(CPG1_MAGIC, 'CPG1');
  assert.equal(CPG1_VERSION, 1);
  assert.equal(CPG1_HEADER_BYTES, 32);
  assert.equal(CPG1_RECORD_STRIDE, 56);

  const seenMods = new Set();
  for (let pad = 0; pad < 8; pad++) {
    const src = makeSampleAvatar(7, { name: `Av\u00e9tar_${'x'.repeat(pad)}` });
    src.normals[3] = -128;
    const buf = encodeCpg1(src);
    const parsed = parseCpg1(buf, { strict: true });
    seenMods.add(parsed.header.metaLen % 4);

    assert.equal(parsed.header.magic, 'CPG1');
    assert.equal(parsed.header.version, 1);
    assert.equal(parsed.header.flags, CPG1_FLAG_HAS_NORMALS | CPG1_FLAG_HAS_RIG);
    assert.equal(parsed.header.hasNormals, true);
    assert.equal(parsed.header.hasRig, true);
    assert.equal(parsed.header.metaPadded % 4, 0);
    assert.equal(parsed.header.metaPadded, (parsed.header.metaLen + 3) & ~3);
    assert.equal(buf.byteLength, 32 + parsed.header.metaPadded + 7 * 56);
    assert.equal(parsed.count, 7);
    assert.equal(parsed.numBones, 10);
    assert.equal(parsed.meta.name, src.meta.name);
    assert.deepEqual(parsed.positions, src.positions);
    assert.deepEqual(parsed.scales, src.scales);
    assert.deepEqual(parsed.quats, src.quats);
    assert.deepEqual(parsed.rgba, src.rgba);
    assert.deepEqual(parsed.boneIdx, src.boneIdx);
    assert.deepEqual(parsed.boneWeights, src.boneWeights);
    assert.deepEqual(parsed.normals, src.normals);
    assert.deepEqual(parsed.confidence, src.confidence);

    // Unaligned byteOffset=3 (exercises DataView fallback path).
    const padded = new Uint8Array(buf.byteLength + 5);
    padded.fill(0xaa);
    padded.set(new Uint8Array(buf), 3);
    const unaligned = parseCpg1(padded.subarray(3, 3 + buf.byteLength), { strict: true });
    assert.deepEqual(unaligned.positions, src.positions);
    assert.deepEqual(unaligned.normals, src.normals);
    assert.deepEqual(unaligned.rgba, src.rgba);
    assert.deepEqual(unaligned.boneIdx, src.boneIdx);
    assert.deepEqual(unaligned.boneWeights, src.boneWeights);
    assert.deepEqual(unaligned.confidence, src.confidence);
  }
  assert.equal(seenMods.size, 4, 'must exercise all 4 metaLen % 4 remainders');

  // Empty (count = 0) unrigged avatar.
  const emptyBuf = encodeCpg1({ meta: { id: 'empty' }, count: 0, numBones: 0 });
  const empty = parseCpg1(emptyBuf, { strict: true });
  assert.equal(empty.count, 0);
  assert.equal(empty.numBones, 0);
  assert.equal(empty.header.hasRig, false);
  assert.equal(empty.header.hasNormals, false);
  assert.equal(empty.positions.length, 0);

  // Float32Array normals quantize to round(clamp(v, -1, 1) * 127).
  const fnBuf = encodeCpg1({
    count: 1,
    positions: new Float32Array([0, 1, 0]),
    scales: new Float32Array([0.01, 0.01, 0.002]),
    quats: new Float32Array([0, 0, 0, 1]),
    normals: new Float32Array([-1.5, 0.5, 1.0]),
  });
  const fnParsed = parseCpg1(fnBuf, { strict: true });
  assert.deepEqual(Array.from(fnParsed.normals), [-127, 64, 127]);
});

await test('CPG1: rejects bad magic, version, stride, truncation, overflow, invalid meta, and OOB bones', () => {
  const valid = encodeCpg1(makeSampleAvatar(3));
  const clone = () => valid.slice(0);

  assert.throws(() => parseCpg1(null), TypeError);
  assert.throws(() => parseCpg1(new ArrayBuffer(31)), /truncated header/);

  // Bad magic
  {
    const b = clone();
    new Uint8Array(b)[3] = 0x32; // CPG2
    assert.throws(() => parseCpg1(b), /invalid magic/);
  }
  // Bad version
  {
    const b = clone();
    new DataView(b).setUint16(4, 2, true);
    assert.throws(() => parseCpg1(b), /unsupported version/);
  }
  // Bad stride
  {
    const b = clone();
    new DataView(b).setUint32(20, 48, true);
    assert.throws(() => parseCpg1(b), /invalid recordStride/);
  }
  // Truncated record (1 byte short)
  assert.throws(() => parseCpg1(valid.slice(0, valid.byteLength - 1)), /truncated records/);
  // Truncated metadata
  assert.throws(() => parseCpg1(valid.slice(0, 36)), /truncated metadata/);
  // Overflow-sized metaLen (0xffffffff)
  {
    const b = clone();
    new DataView(b).setUint32(16, 0xffffffff, true);
    assert.throws(() => parseCpg1(b), /metaLen/);
  }
  // Bounds caps
  assert.throws(() => parseCpg1(valid, { maxGaussians: 2 }), /maxGaussians/);
  assert.throws(() => parseCpg1(valid, { maxBones: 4 }), /maxBones/);
  assert.throws(() => parseCpg1(valid, { maxMetaBytes: 8 }), /maxMetaBytes/);

  // Trailing bytes: allowed by default, rejected under strict/strictLength.
  {
    const ext = new Uint8Array(valid.byteLength + 4);
    ext.set(new Uint8Array(valid));
    assert.equal(parseCpg1(ext).count, 3);
    assert.throws(() => parseCpg1(ext, { strictLength: true }), /trailing bytes/);
  }
  // Non-zero reserved in strict mode.
  {
    const b = clone();
    new DataView(b).setUint32(24, 1, true);
    assert.throws(() => parseCpg1(b, { strict: true }), /reserved/);
  }
  // Non-zero meta padding in strict mode.
  {
    let b = encodeCpg1(makeSampleAvatar(1, { name: 'a' }));
    if (new DataView(b).getUint32(16, true) % 4 === 0) {
      b = encodeCpg1(makeSampleAvatar(1, { name: 'ab' }));
    }
    const ml = new DataView(b).getUint32(16, true);
    new Uint8Array(b)[32 + ml] = 0x7f;
    assert.throws(() => parseCpg1(b, { strict: true }), /padding/);
  }
  // Invalid UTF-8 and non-object JSON metadata.
  {
    const b = clone();
    new Uint8Array(b)[32] = 0xff;
    assert.throws(() => parseCpg1(b), /UTF-8/);
  }
  {
    const b = new ArrayBuffer(36);
    const dv = new DataView(b);
    new Uint8Array(b, 0, 4).set([0x43, 0x50, 0x47, 0x31]);
    dv.setUint16(4, 1, true);
    dv.setUint32(16, 2, true);
    dv.setUint32(20, 56, true);
    new Uint8Array(b, 32, 2).set([0x5b, 0x5d]); // "[]"
    assert.throws(() => parseCpg1(b), /non-null object/);
  }
  // Out-of-range bone index with non-zero weight rejected; zero weight allowed.
  {
    const s = makeSampleAvatar(1);
    s.boneIdx[0] = 10;
    s.boneWeights[0] = 255;
    assert.throws(() => parseCpg1(encodeCpg1(s)), /bone index out of range/);
    s.boneIdx[0] = 0;
    s.boneIdx[3] = 99;
    s.boneWeights[3] = 0;
    assert.equal(parseCpg1(encodeCpg1(s)).count, 1);
  }
  // Strict rejects NaN position and non-positive scale.
  {
    const s = makeSampleAvatar(1);
    s.scales[2] = 0;
    assert.throws(() => parseCpg1(encodeCpg1(s), { strict: true }), /invalid scale/);
    s.scales[2] = 0.002;
    s.positions[1] = NaN;
    assert.throws(() => parseCpg1(encodeCpg1(s), { strict: true }), /non-finite position/);
  }
});

// ---------------------------------------------------------------------------
// 3. avatar_rig.js unit tests + createPoseSmoother + Python cross-check
// ---------------------------------------------------------------------------
function rotateJoints(joints, R, t = [0, 0, 0]) {
  const out = {};
  for (const [k, v] of Object.entries(joints)) {
    const x = R[0] * v[0] + R[1] * v[1] + R[2] * v[2] + t[0];
    const y = R[3] * v[0] + R[4] * v[1] + R[5] * v[2] + t[1];
    const z = R[6] * v[0] + R[7] * v[1] + R[8] * v[2] + t[2];
    out[k] = [x, y, z, v[3] ?? 1.0];
  }
  return out;
}

function det3RowMajor(R) {
  return (
    R[0] * (R[4] * R[8] - R[5] * R[7]) -
    R[1] * (R[3] * R[8] - R[5] * R[6]) +
    R[2] * (R[3] * R[7] - R[4] * R[6])
  );
}

await test('avatar_rig: input formats, identity fallbacks, 360-deg SO(3) equivariance, no limb flips', () => {
  assert.equal(NUM_BONES, 10);
  assert.equal(BONE_NAMES.length, 10);
  assert.equal(BONE_PARENTS.length, 10);
  assert.equal(DEFAULT_MIN_CONF, 0.05);

  const restBones = buildBoneFrames(DEFAULT_REST_JOINTS);
  assert.equal(restBones.length, 10);
  const id10 = new Float32Array(160);
  for (let b = 0; b < 10; b++) {
    id10[b * 16] = id10[b * 16 + 5] = id10[b * 16 + 10] = id10[b * 16 + 15] = 1;
  }

  // Identity when null, empty, no torso anchor, or all below minConf.
  approxVec(computeSkinningMatrices(restBones, null), id10, 1e-7);
  approxVec(computeSkinningMatrices(restBones, {}), id10, 1e-7);
  approxVec(computeSkinningMatrices(restBones, []), id10, 1e-7);
  approxVec(computeSkinningMatrices(restBones, { 0: [0, 1.6, 0, 1] }), id10, 1e-7);
  approxVec(computeSkinningMatrices(restBones, { 5: [0.17, 1.4, 0, 0.01] }), id10, 1e-7);
  approxVec(computeSkinningMatrices(restBones, DEFAULT_REST_JOINTS), id10, 1e-6);
  assert.equal(hasTorsoAnchor({ 0: [0, 1.6, 0, 1] }), false);
  assert.equal(hasTorsoAnchor({ 11: [0.1, 0.9, 0, 0.5] }), true);

  // Empty string key must not alias to joint 0.
  assert.equal(normalizeJoints({ '': [0, 1, 0, 1], '1.5': [0, 1, 0, 1], 17: [0, 1, 0, 1] }).size, 0);

  // Dict, array, Map, [[x,y,z], conf], and {x,y,z,conf} give identical matrices.
  const shifted = rotateJoints(DEFAULT_REST_JOINTS, [0, 0, 1, 0, 1, 0, -1, 0, 0], [0.5, 0.1, -0.3]);
  const arr = new Array(17).fill(null);
  const map = new Map();
  const tupleDict = {};
  const objDict = {};
  for (const [k, v] of Object.entries(shifted)) {
    const i = Number(k);
    arr[i] = v;
    map.set(i, v);
    tupleDict[k] = [[v[0], v[1], v[2]], v[3]];
    objDict[k] = { x: v[0], y: v[1], z: v[2], conf: v[3] };
  }
  const ref = computeSkinningMatrices(restBones, shifted);
  const reused = new Float32Array(16 * 16);
  reused[16 * 10] = 42; // sentinel past bone 9
  const ret = computeSkinningMatrices(restBones, arr, reused);
  assert.equal(ret, reused);
  assert.equal(reused[16 * 10], 42);
  approxVec(reused.subarray(0, 160), ref, 1e-7);
  approxVec(computeSkinningMatrices(restBones, map), ref, 1e-7);
  approxVec(computeSkinningMatrices(restBones, tupleDict), ref, 1e-7);
  approxVec(computeSkinningMatrices(restBones, objDict), ref, 1e-7);

  // Full 360-deg yaw sweep: every bone must equal the exact rigid rotation + translation.
  for (let deg = 0; deg < 360; deg += 15) {
    const rad = (deg * Math.PI) / 180;
    const c = Math.cos(rad);
    const s = Math.sin(rad);
    const R = [c, 0, s, 0, 1, 0, -s, 0, c];
    const t = [0.4 * Math.sin(rad), 0.05, -0.3 * Math.cos(rad)];
    const posed = rotateJoints(DEFAULT_REST_JOINTS, R, t);
    const bones = buildBoneFrames(posed, restBones);
    const mats = computeSkinningMatrices(restBones, posed);
    const expectedM = math3d.m4FromRtRowMajor(R, t);
    for (let b = 0; b < 10; b++) {
      approx(det3RowMajor(bones[b].R), 1.0, 1e-12, `deg=${deg} bone=${b} det`);
      approxVec(mats.subarray(b * 16, b * 16 + 16), expectedM, 1e-6, `deg=${deg} bone=${b}`);
    }
  }

  // Antiparallel shortestArcRotation returns proper SO(3) matrix mapping u -> -u.
  const rAnti = shortestArcRotation([0, -1, 0], [0, 1, 0], [1, 0, 0]);
  approx(det3RowMajor(rAnti), 1.0, 1e-12);
  approxVec([rAnti[1] * -1, rAnti[4] * -1, rAnti[7] * -1], [0, 1, 0], 1e-12);
});

await test('avatar_rig: createPoseSmoother frame-locked bypass, jitter damping, fast tracking, snap', () => {
  const smOff = createPoseSmoother({ enabled: false });
  const raw = { '5': [0.17, 1.42, 0.0, 1.0] };
  assert.equal(smOff.update(raw, 1 / 30), raw);

  const sm = createPoseSmoother({ enabled: true, minCutoffHz: 2.0, beta: 18.0, snapDistM: 0.25 });
  assert.equal(sm.update(raw, 1 / 30, { frameLocked: true }), raw);

  // First sample initializes directly.
  const f0 = sm.update({ '5': [0, 1, 0, 1] }, 1 / 30);
  approxVec(f0['5'], [0, 1, 0, 1], 1e-12);

  // Tiny 4 mm jitter is substantially damped.
  const fJitter = sm.update({ '5': [0.004, 1, 0, 1] }, 1 / 30);
  assert.ok(fJitter['5'][0] > 0 && fJitter['5'][0] < 0.0025, `jitter damped: ${fJitter['5'][0]}`);

  // Fast sustained motion (0.10 m per 1/30 s = 3 m/s) has minimal lag.
  sm.reset();
  let last = null;
  for (let i = 0; i < 6; i++) {
    last = sm.update({ '5': [i * 0.10, 1, 0, 1] }, 1 / 30);
  }
  const lag = 0.50 - last['5'][0];
  assert.ok(lag >= 0 && lag < 0.02, `fast-motion lag should be tiny, got ${lag}`);

  // Discontinuity >= snapDistM snaps immediately with zero lag.
  const fSnap = sm.update({ '5': [2.0, 1, 0, 1] }, 1 / 30);
  approx(fSnap['5'][0], 2.0, 1e-12);
});

await test('Python cross-check: avatar_rig.js & projectGaussianEwa2D vs central/avatar_rig.py (< 1e-5 m)', () => {
  const pyRigPath = path.join(REPO_ROOT, 'central/avatar_rig.py');
  assert.ok(fs.existsSync(pyRigPath), 'central/avatar_rig.py must exist');

  const pyCode = `
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.getcwd())
from central import avatar_rig as ar

def rot_xyz(rx, ry, rz):
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
    Ry = np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
    Rz = np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])
    return Rz @ Ry @ Rx

def xform(j, R, t):
    out = {}
    for k, v in j.items():
        p = R @ np.array(v[:3], dtype=float) + np.array(t, dtype=float)
        out[str(k)] = [float(p[0]), float(p[1]), float(p[2]), float(v[3])]
    return out

base = {str(k): list(v) for k, v in ar.DEFAULT_REST_JOINTS.items()}
rest_bones = ar.build_bone_frames(base)

# Articulated walking-like pose
walk = dict(base)
walk["7"] = [0.24, 1.15, 0.14, 0.9]
walk["9"] = [0.22, 0.98, 0.34, 0.85]
walk["8"] = [-0.25, 1.16, -0.12, 0.9]
walk["10"] = [-0.24, 0.96, 0.04, 0.8]
walk["13"] = [0.10, 0.52, -0.16, 0.95]
walk["15"] = [0.10, 0.11, -0.35, 0.9]
walk["14"] = [-0.10, 0.53, 0.18, 0.95]
walk["16"] = [-0.10, 0.09, 0.08, 0.9]
walk["3"] = [0.06, 1.63, 0.035, 0.9]
walk["4"] = [-0.06, 1.63, -0.035, 0.9]

cases = [
    ("rest", base, True),
    ("walk_rot_1", xform(walk, rot_xyz(0.18, 2.35, -0.12), [0.7, -0.05, -1.2]), True),
    ("walk_rot_180", xform(walk, rot_xyz(-0.1, math.pi, 0.08), [-0.4, 0.2, 0.9]), True),
    ("sim13_no_face", {k: v for k, v in xform(walk, rot_xyz(0.05, -1.7, 0.02), [0.1, 0, 0.2]).items() if k not in ("1","2","3","4")}, True),
    ("minimal_7_bent", {k: v for k, v in xform(walk, rot_xyz(0.0, 1.1, 0.0), [0.2, 0, -0.1]).items() if k in ("0","5","6","9","10","11","12")}, True),
    ("minimal_7_no_rest", {k: v for k, v in walk.items() if k in ("0","5","6","9","10","11","12")}, False),
    ("eyes_only_head", {k: v for k, v in walk.items() if k not in ("0","3","4")}, True),
    ("single_ear_head", {k: v for k, v in walk.items() if k not in ("0","1","2","4")}, True),
    ("no_face_at_all", {k: v for k, v in walk.items() if k not in ("0","1","2","3","4")}, True),
    ("flipped_ears", {**walk, "3": [-0.07, 1.63, 0.0, 1.0], "4": [0.07, 1.63, 0.0, 1.0]}, True),
    ("tiny_head", {**{k: v for k, v in base.items() if k not in ("1","2","3","4")}, "0": [0.0, 1.425, 0.0, 1.0]}, True),
    ("missing_knees_ik", {k: v for k, v in walk.items() if k not in ("13","14")}, True),
    ("missing_wrists_ankles", {k: v for k, v in walk.items() if k not in ("9","10","15","16")}, True),
    ("overextended_arm", {**{k: v for k, v in base.items() if k != "7"}, "9": [0.95, 1.42, 0.0, 1.0]}, True),
    ("overhead_antiparallel", {**base, "7": [0.17, 1.70, 0.0, 1.0], "9": [0.17, 1.95, 0.0, 1.0]}, True),
    ("missing_l_sh_r_hip", {k: v for k, v in walk.items() if k not in ("5","12")}, True),
    ("missing_both_hips", {k: v for k, v in walk.items() if k not in ("11","12","13","14","15","16")}, True),
    ("missing_both_shoulders", {k: v for k, v in walk.items() if k not in ("5","6","7","8","9","10")}, True),
    ("low_conf_dropout", {**walk, "7": [9, 9, 9, 0.02], "13": [9, 9, 9, 0.049]}, True),
    ("empty", {}, True),
]

# Also include a real frame from web/data/walk_skeletons.json if present.
ws_path = os.path.join(os.getcwd(), "web/data/walk_skeletons.json")
if os.path.exists(ws_path):
    with open(ws_path, "r") as f:
        ws = json.load(f)
    frames = ws.get("frames") or []
    for fi in (0, len(frames)//2, len(frames)-1):
        if 0 <= fi < len(frames):
            cases.append((f"walk_skel_{fi}", frames[fi], True))

out_cases = []
for name, joints, use_rest in cases:
    rb = rest_bones if use_rest else None
    bf = ar.build_bone_frames(joints, rest_bones=rb)
    sm = ar.compute_skinning_matrices(rest_bones, joints)
    out_cases.append({"name": name, "joints": joints, "use_rest": use_rest, "bones": bf, "mats": sm.tolist()})

# Also verify forward_skin_gaussians pos & cov3d against JS projectGaussianEwa2D.
g = {
    "positions": np.array([[0.22, 1.25, 0.05], [-0.11, 0.65, -0.02], [0.02, 1.58, 0.04]], dtype=np.float32),
    "scales": np.array([[0.018, 0.009, 0.002], [0.015, 0.011, 0.003], [0.012, 0.007, 0.002]], dtype=np.float32),
    "quats": np.array([[0.2, -0.3, 0.4, 0.84], [-0.5, 0.1, 0.2, 0.83], [0.0, 0.7071, 0.0, 0.7071]], dtype=np.float32),
    "bone_idx": np.array([[2, 0, 3, 0], [8, 9, 0, 0], [1, 0, 0, 0]], dtype=np.uint8),
    "bone_weights": np.array([[160, 70, 25, 0], [190, 65, 0, 0], [220, 35, 0, 0]], dtype=np.uint8),
}
sm_walk = ar.compute_skinning_matrices(rest_bones, cases[1][1])
pw, covw, _ = ar.forward_skin_gaussians(g, sm_walk)

print(json.dumps({
    "bone_names": list(ar.BONE_NAMES),
    "bone_parents": list(ar.BONE_PARENTS),
    "rest_bones": rest_bones,
    "cases": out_cases,
    "fwd": {
        "joints": cases[1][1],
        "positions": g["positions"].tolist(),
        "scales": g["scales"].tolist(),
        "quats": g["quats"].tolist(),
        "bone_idx": g["bone_idx"].tolist(),
        "bone_weights": g["bone_weights"].tolist(),
        "pos_w": pw.tolist(),
        "cov_w": covw.tolist(),
    },
}))
`;

  const raw = execFileSync('python3', ['-c', pyCode], {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    maxBuffer: 16 * 1024 * 1024,
  });
  const py = JSON.parse(raw);
  assert.deepEqual(Array.from(BONE_NAMES), py.bone_names);
  assert.deepEqual(Array.from(BONE_PARENTS), py.bone_parents);

  let maxBoneErr = 0;
  let maxMatErr = 0;
  for (const c of py.cases) {
    const jsBones = buildBoneFrames(c.joints, c.use_rest ? py.rest_bones : null);
    assert.equal(jsBones.length, 10, c.name);
    for (let b = 0; b < 10; b++) {
      assert.equal(jsBones[b].name, c.bones[b].name);
      assert.equal(jsBones[b].parent, c.bones[b].parent);
      for (let k = 0; k < 3; k++) {
        maxBoneErr = Math.max(maxBoneErr, Math.abs(jsBones[b].origin[k] - c.bones[b].origin[k]));
        maxBoneErr = Math.max(maxBoneErr, Math.abs(jsBones[b].end[k] - c.bones[b].end[k]));
      }
      for (let k = 0; k < 9; k++) {
        maxBoneErr = Math.max(maxBoneErr, Math.abs(jsBones[b].R[k] - c.bones[b].R[k]));
      }
      assert.ok(maxBoneErr < 1e-10, `${c.name} bone ${b} err=${maxBoneErr}`);
    }

    const jsMats = computeSkinningMatrices(py.rest_bones, c.joints);
    for (let b = 0; b < 10; b++) {
      const pm = c.mats[b]; // row-major 4x4
      for (let row = 0; row < 4; row++) {
        for (let col = 0; col < 4; col++) {
          const jv = jsMats[b * 16 + col * 4 + row]; // column-major
          const pv = pm[row][col];
          const err = Math.abs(jv - pv);
          if (err > maxMatErr) maxMatErr = err;
          assert.ok(err < 1e-6, `${c.name} mat[${b}][${row}][${col}] js=${jv} py=${pv}`);
        }
      }
    }
  }

  // Cross-check forward-skinned Gaussian positions and projected 2D covariance.
  const fwd = py.fwd;
  const jsSkin = computeSkinningMatrices(py.rest_bones, fwd.joints);
  const view = math3d.m4LookAt([1.5, 1.4, 2.2], [0.5, 0.9, -1.0], [0, 1, 0]);
  const proj = math3d.m4Perspective((50 * Math.PI) / 180, 1280 / 800, 0.04, 60);
  const vpW = 1280, vpH = 800;
  const fx = 0.5 * proj[0] * vpW;
  const fy = 0.5 * proj[5] * vpH;

  for (let i = 0; i < fwd.positions.length; i++) {
    const res = projectGaussianEwa2D({
      pos: fwd.positions[i],
      scale: fwd.scales[i],
      quat: fwd.quats[i],
      boneIdx: fwd.bone_idx[i],
      boneWeights: fwd.bone_weights[i],
      boneMats: jsSkin,
      view,
      proj,
      viewportW: vpW,
      viewportH: vpH,
    });
    assert.equal(res.culled, false, `gaussian ${i} should be visible`);
    approxVec(res.pWorld, fwd.pos_w[i], 1e-5, `fwd pos_w[${i}]`);

    // Explicit J * W * cov_w * W^T * J^T + 0.3 * I from Python's cov_w.
    const cw = fwd.cov_w[i];
    const W = [
      [view[0], view[4], view[8]],
      [view[1], view[5], view[9]],
      [view[2], view[6], view[10]],
    ];
    const tz = -res.pCam[2];
    const J = [
      [fx / tz, 0, (fx * res.pCam[0]) / (tz * tz)],
      [0, fy / tz, (fy * res.pCam[1]) / (tz * tz)],
    ];
    const JW = [0, 1].map((r) => [0, 1, 2].map((c) =>
      J[r][0] * W[0][c] + J[r][1] * W[1][c] + J[r][2] * W[2][c]
    ));
    const JWC = [0, 1].map((r) => [0, 1, 2].map((c) =>
      JW[r][0] * cw[0][c] + JW[r][1] * cw[1][c] + JW[r][2] * cw[2][c]
    ));
    const c00 = JWC[0][0] * JW[0][0] + JWC[0][1] * JW[0][1] + JWC[0][2] * JW[0][2] + 0.3;
    const c01 = JWC[0][0] * JW[1][0] + JWC[0][1] * JW[1][1] + JWC[0][2] * JW[1][2];
    const c11 = JWC[1][0] * JW[1][0] + JWC[1][1] * JW[1][1] + JWC[1][2] * JW[1][2] + 0.3;
    approxVec(res.cov2d, [c00, c01, c11], 1e-4, `fwd cov2d[${i}]`);
  }
  console.log(`      (checked ${py.cases.length} poses; maxBoneErr=${maxBoneErr.toExponential(2)}, maxMatErr=${maxMatErr.toExponential(2)})`);
});

await test('Python cross-check: CPG1 binary interop & EWA rasterizer vs central/avatar_3dgs.py', () => {
  const py3dgsPath = path.join(REPO_ROOT, 'central/avatar_3dgs.py');
  assert.ok(fs.existsSync(py3dgsPath), 'central/avatar_3dgs.py must exist');

  const src = makeSampleAvatar(6, { name: 'Interop_\u00fc' });
  const jsBuf = Buffer.from(encodeCpg1(src));
  const pyCode = `
import base64, json, os, sys
import numpy as np
sys.path.insert(0, os.getcwd())
from central import avatar_3dgs as a3

raw = base64.b64decode(sys.stdin.read().strip())
dec = a3.decode_cpg1(raw)
reenc = a3.encode_cpg1(dec)

# Also render a single tilted anisotropic Gaussian via render_cpg1_view to
# cross-check EWA projection center, orientation, and 3-sigma alpha.
one = {
    "positions": np.array([[0.18, 0.12, -2.0]], dtype=np.float32),
    "scales": np.array([[0.12, 0.025, 0.005]], dtype=np.float32),
    "quats": np.array([[0.0, 0.0, 0.38268343, 0.92387953]], dtype=np.float32), # +45 deg around Z
    "rgba": np.array([[220, 120, 60, 230]], dtype=np.uint8),
}
one_bytes = a3.encode_cpg1(one, meta={"id": "one", "tier": "high"})
V = np.eye(4, dtype=np.float64)
W, H = 160, 120
f = 1.0 / np.tan(np.deg2rad(50.0) * 0.5)
near, far = 0.05, 50.0
P = np.array([
    [f / (W / H), 0.0, 0.0, 0.0],
    [0.0, f, 0.0, 0.0],
    [0.0, 0.0, (far + near) / (near - far), (2 * far * near) / (near - far)],
    [0.0, 0.0, -1.0, 0.0],
], dtype=np.float64)
rgb, alpha, depth = a3.render_cpg1_view(one_bytes, V, P, W, H, camera_convention="opengl")
ys, xs = np.where(alpha > 0.05)
w_a = alpha[ys, xs]
cx = float(np.sum(xs * w_a) / np.sum(w_a))
cy = float(np.sum(ys * w_a) / np.sum(w_a))
# In image coords (y down), +45 deg around +Z (x right, y up) runs bottom-left to top-right => cov(x, y_down) < 0.
cov_xy_down = float(np.sum((xs - cx) * (ys - cy) * w_a) / np.sum(w_a))

print(json.dumps({
    "reenc_b64": base64.b64encode(reenc).decode("ascii"),
    "normals_i8": dec["normals_i8"].reshape(-1).tolist(),
    "one_b64": base64.b64encode(one_bytes).decode("ascii"),
    "one_cx": cx,
    "one_cy": cy,
    "one_cov_xy_down": cov_xy_down,
    "one_max_alpha": float(alpha.max()),
}))
`;
  const out = JSON.parse(execFileSync('python3', ['-c', pyCode], {
    cwd: REPO_ROOT,
    input: jsBuf.toString('base64'),
    encoding: 'utf8',
    maxBuffer: 16 * 1024 * 1024,
  }));
  // Raw decoded int8 normals must match bit-for-bit.
  assert.deepEqual(out.normals_i8, Array.from(src.normals));

  const pyBuf = Buffer.from(out.reenc_b64, 'base64');
  const reparsed = parseCpg1(pyBuf, { strict: true });
  assert.equal(reparsed.count, src.count);
  assert.equal(reparsed.numBones, src.numBones);
  assert.equal(reparsed.meta.name, src.meta.name);
  approxVec(reparsed.positions, src.positions, 1e-6);
  approxVec(reparsed.scales, src.scales, 1e-6);
  approxVec(reparsed.quats, src.quats, 1e-6);
  assert.deepEqual(reparsed.rgba, src.rgba);
  assert.deepEqual(reparsed.boneIdx, src.boneIdx);
  assert.deepEqual(reparsed.boneWeights, src.boneWeights);
  assert.deepEqual(reparsed.confidence, src.confidence);
  for (let i = 0; i < src.normals.length; i++) {
    assert.ok(
      Math.abs(reparsed.normals[i] - src.normals[i]) <= 1,
      `normal[${i}] mismatch: ${reparsed.normals[i]} vs ${src.normals[i]}`
    );
  }

  // Parse Python-originated CPG1 and verify EWA center & +45 deg tilt match render_cpg1_view.
  const oneParsed = parseCpg1(Buffer.from(out.one_b64, 'base64'), { strict: true });
  assert.equal(oneParsed.count, 1);
  assert.equal(oneParsed.header.hasRig, false);
  const W = 160, H = 120;
  const proj = math3d.m4Perspective((50 * Math.PI) / 180, W / H, 0.05, 50.0);
  const ewa = projectGaussianEwa2D({
    pos: oneParsed.positions,
    scale: oneParsed.scales,
    quat: oneParsed.quats,
    view: math3d.m4Identity(),
    proj,
    viewportW: W,
    viewportH: H,
  });
  assert.equal(ewa.culled, false);
  const jsCx = (ewa.ndcCenter[0] * 0.5 + 0.5) * W - 0.5;
  const jsCyDown = (0.5 - ewa.ndcCenter[1] * 0.5) * H - 0.5;
  approx(jsCx, out.one_cx, 0.75, 'EWA center X vs render_cpg1_view');
  approx(jsCyDown, out.one_cy, 0.75, 'EWA center Y vs render_cpg1_view');
  // In Y-up NDC, cov01 > 0; in Y-down image coords, cov_xy_down < 0.
  assert.ok(ewa.cov2d[1] > 10, `expected positive Y-up cov01, got ${ewa.cov2d[1]}`);
  assert.ok(out.one_cov_xy_down < -10, `expected negative Y-down cov_xy, got ${out.one_cov_xy_down}`);
  assert.ok(out.one_max_alpha > 0.85);
});

// ---------------------------------------------------------------------------
// 4. avatar_sort_worker.js (16-bit counting sort, 50k perf, async ping-pong)
// ---------------------------------------------------------------------------
await test('sortGaussiansByDepth: computeViewRowZ, back-to-front, 4-bone LBS, edge cases, 50k perf', () => {
  const view = math3d.m4LookAt([1.2, 1.5, 3.0], [0, 0.9, 0], [0, 1, 0]);
  const model = math3d.m4Mul(math3d.m4FromYawXZ(0.7, 0.3, -0.4, 0.1), math3d.m4Scale(0.5));
  const mv = math3d.m4Mul(view, model);
  const rowZ = computeViewRowZ(view, model);
  approxVec(rowZ, [mv[2], mv[6], mv[10], mv[14]], 1e-6);

  // Camera at (0, 0, 3) looking at origin: z=-2 is farthest (z_cam=-5), z=+2 is closest (z_cam=-1).
  const vFront = math3d.m4LookAt([0, 0, 3], [0, 0, 0], [0, 1, 0]);
  const rFront = computeViewRowZ(vFront);
  const pos = new Float32Array([
    0, 0, 2.0,   // idx 0: z_cam = -1 (nearest)
    0, 0, -2.0,  // idx 1: z_cam = -5 (farthest)
    0, 0, 0.0,   // idx 2: z_cam = -3
    0, 0, -0.5,  // idx 3: z_cam = -3.5
  ]);
  const order = sortGaussiansByDepth(pos, null, null, null, 4, rFront);
  assert.deepEqual(Array.from(order), [1, 3, 2, 0]);

  // 4-bone LBS reorders identical canonical origins by deformed bone translations.
  const bMats = new Float32Array(32);
  bMats.set(math3d.m4Translate(0, 0, -2.0), 0); // bone 0 -> far
  bMats.set(math3d.m4Translate(0, 0, 1.0), 16); // bone 1 -> near
  const pSame = new Float32Array([0, 0, 0, 0, 0, 0, 0, 0, 0]);
  const bIdx = new Uint8Array([
    1, 0, 0, 0,  // pure bone 1 -> z=+1 (nearest)
    0, 1, 0, 0,  // 50/50 -> z=-0.5 (mid)
    0, 0, 0, 0,  // pure bone 0 -> z=-2 (farthest)
  ]);
  const bW = new Uint8Array([
    255, 0, 0, 0,
    100, 100, 0, 0, // intentionally sums to 200 (tests renormalization)
    255, 0, 0, 0,
  ]);
  const skinnedOrder = sortGaussiansByDepth(pSame, bIdx, bW, bMats, 3, rFront);
  assert.deepEqual(Array.from(skinnedOrder), [2, 1, 0]);

  // Edge cases: count=0, count=1, all-equal, NaN/Inf, OOB bone index, zero weights.
  assert.equal(sortGaussiansByDepth(pos, null, null, null, 0, rFront).length, 0);
  assert.deepEqual(Array.from(sortGaussiansByDepth(pos, null, null, null, 1, rFront)), [0]);
  assert.deepEqual(Array.from(sortGaussiansByDepth(pSame, null, null, null, 3, rFront)), [0, 1, 2]);
  const badPos = new Float32Array([0, 0, 1, NaN, 0, 0, 0, 0, -1, 0, 0, Infinity]);
  const badOrder = sortGaussiansByDepth(badPos, null, null, null, 4, rFront);
  assert.deepEqual(Array.from(badOrder).sort(), [0, 1, 2, 3]);
  assert.ok(badOrder.indexOf(2) < badOrder.indexOf(0), 'z=-1 must precede z=+1 even with NaN/Inf');

  // 50,000-splat rigged sort: zero-realloc scratch reuse + monotonicity + timing.
  const N = 50000;
  const p50 = new Float32Array(N * 3);
  const bi50 = new Uint8Array(N * 4);
  const bw50 = new Uint8Array(N * 4);
  let seed = 0x12345678;
  const rand = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  for (let i = 0; i < N; i++) {
    p50[i * 3] = (rand() - 0.5) * 0.8;
    p50[i * 3 + 1] = rand() * 1.8;
    p50[i * 3 + 2] = (rand() - 0.5) * 0.6;
    bi50[i * 4] = i % 10;
    bi50[i * 4 + 1] = (i + 1) % 10;
    if ((i & 3) === 0) {
      bw50[i * 4] = 175;
      bw50[i * 4 + 1] = 80;
    } else {
      bw50[i * 4] = 255;
    }
  }
  const mats10 = new Float32Array(160);
  for (let b = 0; b < 10; b++) {
    mats10.set(math3d.m4FromYawXZ(b * 0.2, 0.05 * b, -0.04 * b, 0), b * 16);
  }
  const out50 = new Uint32Array(N);
  const scratch = createSortScratch(N, 10);
  const origCounts = scratch.counts;
  const origDepths = scratch.depths;
  const origKeys = scratch.keys;
  const origRows = scratch.boneRows;

  // Warmup (allow V8 JIT tier-up) then measure best of 10 runs.
  for (let w = 0; w < 5; w++) {
    sortGaussiansByDepth(p50, bi50, bw50, mats10, N, rowZ, out50, scratch);
  }
  let bestMs = Infinity;
  for (let r = 0; r < 10; r++) {
    const t0 = performance.now();
    const res = sortGaussiansByDepth(p50, bi50, bw50, mats10, N, rowZ, out50, scratch);
    const dt = performance.now() - t0;
    if (dt < bestMs) bestMs = dt;
    assert.equal(res, out50);
  }
  assert.equal(scratch.counts, origCounts);
  assert.equal(scratch.depths, origDepths);
  assert.equal(scratch.keys, origKeys);
  assert.equal(scratch.boneRows, origRows);

  // Verify permutation and monotonic ascending depth within 16-bit bucket precision.
  const seen = new Uint8Array(N);
  let minD = Infinity, maxD = -Infinity;
  for (let i = 0; i < N; i++) {
    const d = scratch.depths[i];
    if (d < minD) minD = d;
    if (d > maxD) maxD = d;
  }
  const bucketTol = ((maxD - minD) / 65535) * 1.05 + 1e-6;
  let prevD = -Infinity;
  for (let i = 0; i < N; i++) {
    const idx = out50[i];
    assert.equal(seen[idx], 0, `duplicate index ${idx}`);
    seen[idx] = 1;
    const d = scratch.depths[idx];
    assert.ok(d + bucketTol >= prevD, `not sorted at ${i}: ${d} < ${prevD}`);
    prevD = d;
  }
  console.log(`      (50k rigged 16-bit sort best-of-10: ${bestMs.toFixed(2)} ms)`);
});

await test('AvatarSortClient: frame-1 sync, async ping-pong, coalescing, stale-gen discard, error fallback', () => {
  const instances = [];
  class MockWorker {
    constructor(url, opts) {
      this.url = url;
      this.opts = opts;
      this.inbox = [];
      this.terminated = false;
      this.onmessage = null;
      this.onerror = null;
      this.transferredOut = [];
      this._handler = createSortWorkerHandler((payload, transfers) => {
        if (!this.terminated && this.onmessage) {
          this.onmessage({ data: payload, transfers });
        }
      });
      instances.push(this);
    }
    postMessage(msg, transfers = []) {
      this.inbox.push({ msg, transfers });
      if (msg.op === 'sort' && transfers.length > 0) {
        this.transferredOut.push(transfers[0]);
      }
    }
    flushOne() {
      const item = this.inbox.shift();
      if (item) this._handler(item.msg);
      return Boolean(item);
    }
    flushAll() {
      while (this.inbox.length > 0) this.flushOne();
    }
    terminate() { this.terminated = true; }
  }

  const pos = new Float32Array([0, 0, 1, 0, 0, -1, 0, 0, 0]);
  const client = new AvatarSortClient({ useWorker: true, WorkerImpl: MockWorker });
  client.setAvatar({ count: 3, positions: pos });
  assert.equal(instances.length, 1);
  const w = instances[0];
  assert.equal(w.opts.type, 'module');
  w.flushOne(); // process 'load'

  // Frame 1 MUST sort synchronously immediately!
  assert.equal(client.requestSort([0, 0, 1, -3], null, { poseVersion: 1 }), true);
  let got = null;
  assert.equal(client.consumeReadyOrder((ord) => { got = Array.from(ord); }), true);
  assert.deepEqual(got, [1, 2, 0]);
  assert.equal(client.getStats().syncSortCount, 1);

  // Unchanged view + poseVersion is skipped.
  assert.equal(client.requestSort([0, 0, 1, -3], null, { poseVersion: 1 }), false);

  // Frame 2 dispatches async; frames 3 and 4 coalesce so only frame 4 runs next.
  assert.equal(client.requestSort([0, 0, -1, -3], null, { poseVersion: 1 }), true);
  assert.equal(client.getStats().inFlight, true);
  assert.equal(client.requestSort([1, 0, 0, -3], null, { poseVersion: 1 }), true);
  assert.equal(client.requestSort([0, 0, 1, -3], null, { poseVersion: 2 }), true);
  assert.equal(w.inbox.length, 1, 'only 1 sort message in flight');
  const firstBuf = w.transferredOut[0];

  // Complete frame 2 -> immediately dispatches coalesced frame 4 (skipping frame 3).
  w.flushOne();
  assert.equal(client.consumeReadyOrder((ord) => { got = Array.from(ord); }), true);
  assert.deepEqual(got, [0, 2, 1]); // reversed view
  assert.equal(w.inbox.length, 1);
  assert.equal(client.getStats().asyncSortCount, 1);

  // Complete frame 4, consume, and verify ping-pong buffer reuse on frame 5.
  w.flushOne();
  assert.equal(client.consumeReadyOrder((ord) => { got = Array.from(ord); }), true);
  assert.deepEqual(got, [1, 2, 0]);
  assert.equal(client.getStats().pooledBuffers, 2);

  client.requestSort([0, 0, -1, -3], null, { poseVersion: 2 });
  const reusedBuf = w.transferredOut[w.transferredOut.length - 1];
  assert.ok(reusedBuf === firstBuf || reusedBuf === w.transferredOut[1], 'must recycle ping-pong ArrayBuffer');

  // forceSync supersedes in-flight async sort.
  client.requestSort([0, 0, 1, -3], null, { forceSync: true, poseVersion: 3 });
  assert.equal(client.consumeReadyOrder((ord) => { got = Array.from(ord); }), true);
  assert.deepEqual(got, [1, 2, 0]);
  w.flushOne(); // stale async reply arrives -> must be discarded!
  assert.equal(client.hasReadyOrder(), false);

  // Stale generation discarded after setAvatar while sort is in flight.
  client.requestSort([0, 0, -1, -3], null, { poseVersion: 4 });
  const pos2 = new Float32Array([0, 0, 5, 0, 0, -5]);
  client.setAvatar({ count: 2, positions: pos2 });
  client.requestSort([0, 0, 1, -10], null, { poseVersion: 1 }); // frame 1 sync for gen 2
  client.consumeReadyOrder((ord) => { got = Array.from(ord); });
  assert.deepEqual(got, [1, 0]);
  client.requestSort([0, 0, -1, -10], null, { poseVersion: 2 }); // queued behind gen 1
  w.flushOne(); // gen 1 sort completes -> discarded, dispatches gen 2 sort
  assert.equal(client.hasReadyOrder(), false);
  w.flushAll(); // gen 2 load + gen 2 sort
  assert.equal(client.consumeReadyOrder((ord) => { got = Array.from(ord); }), true);
  assert.deepEqual(got, [0, 1]);

  // Worker error triggers permanent synchronous fallback.
  w.onerror(new Error('boom'));
  assert.equal(w.terminated, true);
  assert.equal(client.isUsingWorker(), false);
  client.requestSort([0, 0, 1, -10], null, { poseVersion: 3 });
  assert.equal(client.consumeReadyOrder((ord) => { got = Array.from(ord); }), true);
  assert.deepEqual(got, [1, 0]);

  client.dispose();
});

// ---------------------------------------------------------------------------
// 5. projectGaussianEwa2D & packAvatarTextures & Avatar3DGSRenderer
// ---------------------------------------------------------------------------
await test('projectGaussianEwa2D: finite-diff Jacobian, ray-aligned needle, anisotropy, asymmetric WebXR, bias, clamp, cull', () => {
  const vpW = 1000, vpH = 800;
  const view = math3d.m4LookAt([0.4, 1.3, 2.5], [0, 0.9, 0], [0, 1, 0]);
  // Asymmetric off-center WebXR left-eye frustum (wider temporal FOV than nasal).
  const xrProj = makeAsymmetricPerspective(-0.065, 0.042, -0.048, 0.056, 0.05, 50.0);
  assert.notEqual(xrProj[8], 0);
  assert.notEqual(xrProj[9], 0);

  const pos = [0.25, 1.15, -0.1];
  const scale = [0.04, 0.01, 0.003];
  const quat = math3d.quatNormalize([0.2, 0.35, -0.4, 0.82]);

  const res = projectGaussianEwa2D({
    pos, scale, quat, view, proj: xrProj, viewportW: vpW, viewportH: vpH,
  });
  assert.equal(res.culled, false);

  // Verify Jacobian via central finite differences of screen-pixel projection!
  const projectPx = (pw) => {
    const pc = math3d.m4TransformPoint(view, pw);
    const cx = xrProj[0] * pc[0] + xrProj[8] * pc[2];
    const cy = xrProj[5] * pc[1] + xrProj[9] * pc[2];
    const cw = -pc[2];
    return [(cx / cw * 0.5 + 0.5) * vpW, (cy / cw * 0.5 + 0.5) * vpH];
  };
  const eps = 1e-5;
  const Jw = [[0, 0, 0], [0, 0, 0]];
  for (let a = 0; a < 3; a++) {
    const pp = pos.slice(); pp[a] += eps;
    const pm = pos.slice(); pm[a] -= eps;
    const sp = projectPx(pp);
    const sm = projectPx(pm);
    Jw[0][a] = (sp[0] - sm[0]) / (2 * eps);
    Jw[1][a] = (sp[1] - sm[1]) / (2 * eps);
  }
  const rm = math3d.m4FromQuatTranslation(quat);
  const cols = [
    [rm[0] * scale[0], rm[1] * scale[0], rm[2] * scale[0]],
    [rm[4] * scale[1], rm[5] * scale[1], rm[6] * scale[1]],
    [rm[8] * scale[2], rm[9] * scale[2], rm[10] * scale[2]],
  ];
  let fd00 = 0.3, fd01 = 0, fd11 = 0.3;
  for (let k = 0; k < 3; k++) {
    const u = Jw[0][0] * cols[k][0] + Jw[0][1] * cols[k][1] + Jw[0][2] * cols[k][2];
    const v = Jw[1][0] * cols[k][0] + Jw[1][1] * cols[k][1] + Jw[1][2] * cols[k][2];
    fd00 += u * u;
    fd01 += u * v;
    fd11 += v * v;
  }
  approxVec(res.cov2d, [fd00, fd01, fd11], 1e-3, 'finite-diff asymmetric WebXR cov2d');

  // Verify exact eigen-decomposition & anisotropy & CCW basis.
  const [c00, c01, c11] = res.cov2d;
  approx(c00 * res.v1[0] + c01 * res.v1[1], res.lambda1 * res.v1[0], 1e-9);
  approx(c01 * res.v1[0] + c11 * res.v1[1], res.lambda1 * res.v1[1], 1e-9);
  approx(c00 * res.v2[0] + c01 * res.v2[1], res.lambda2 * res.v2[0], 1e-9);
  approx(c01 * res.v2[0] + c11 * res.v2[1], res.lambda2 * res.v2[1], 1e-9);
  approx(res.v1[0] * res.v2[0] + res.v1[1] * res.v2[1], 0, 1e-12);
  approx(res.v1[0] * res.v2[1] - res.v1[1] * res.v2[0], 1, 1e-12);
  assert.ok(res.r1 > res.r2 * 2.0, `expected anisotropic quad (r1=${res.r1}, r2=${res.r2})`);

  // Ray-aligned needle off-axis projects to ~0.3 * I (catches dsx/dz sign bugs!).
  const idView = math3d.m4Identity();
  const symProj = math3d.m4Perspective(Math.PI / 3, vpW / vpH, 0.05, 50);
  const rayPos = [0.6, -0.4, -2.0];
  const rayDir = math3d.v3Norm(rayPos);
  const qRay = math3d.quatFromUnitVectors([0, 0, 1], rayDir);
  const needle = projectGaussianEwa2D({
    pos: rayPos, scale: [1e-5, 1e-5, 0.5], quat: qRay,
    view: idView, proj: symProj, viewportW: vpW, viewportH: vpH,
  });
  assert.equal(needle.culled, false);
  approxVec(needle.cov2d, [0.3, 0.0, 0.3], 1e-3, 'ray-aligned needle collapses to EWA filter');

  // Hybrid depth bias increases ndcZ while keeping ndcCenter and cov2d identical.
  const biased = projectGaussianEwa2D({
    pos, scale, quat, view, proj: xrProj, viewportW: vpW, viewportH: vpH, depthBiasM: 0.018,
  });
  assert.ok(biased.ndcZ > res.ndcZ, 'depthBiasM must push splat farther from camera');
  approxVec(biased.ndcCenter, res.ndcCenter, 1e-12);
  approxVec(biased.cov2d, res.cov2d, 1e-12);

  // Dollhouse modelMat uniform scale (0.25) scales pWorld and depth bias proportionally.
  const dh = projectGaussianEwa2D({
    pos: [0, 0, -4], scale: [0.04, 0.04, 0.04], modelMat: math3d.m4Scale(0.25),
    view: idView, proj: symProj, viewportW: vpW, viewportH: vpH, depthBiasM: 0.02,
  });
  approxVec(dh.pWorld, [0, 0, -1], 1e-12);
  const dhRef = projectGaussianEwa2D({
    pos: [0, 0, -1], scale: [0.01, 0.01, 0.01],
    view: idView, proj: symProj, viewportW: vpW, viewportH: vpH, depthBiasM: 0.005,
  });
  approx(dh.ndcZ, dhRef.ndcZ, 1e-12);
  approxVec(dh.cov2d, dhRef.cov2d, 1e-9);

  // Max screen radius clamp for grazing-camera splat.
  const grazing = projectGaussianEwa2D({
    pos: [0, 0, -0.06], scale: [0.5, 0.5, 0.01],
    view: idView, proj: symProj, viewportW: vpW, viewportH: vpH, maxRadiusPx: 256,
  });
  assert.equal(grazing.culled, false);
  assert.equal(grazing.r1, 256);
  assert.equal(grazing.r2, 256);

  // Culling checks.
  assert.equal(projectGaussianEwa2D({
    pos: [0, 0, -0.04], scale: [0.01, 0.01, 0.01], view: idView, proj: symProj, viewportW: vpW, viewportH: vpH,
  }).reason, 'behind_near');
  assert.equal(projectGaussianEwa2D({
    pos: [0, 0, 1.0], scale: [0.01, 0.01, 0.01], view: idView, proj: symProj, viewportW: vpW, viewportH: vpH,
  }).reason, 'behind_near');
  assert.equal(projectGaussianEwa2D({
    pos: [50, 0, -2.0], scale: [0.01, 0.01, 0.01], view: idView, proj: symProj, viewportW: vpW, viewportH: vpH,
  }).reason, 'frustum');
  assert.equal(projectGaussianEwa2D({
    pos: [0, 0, -100.0], scale: [0.01, 0.01, 0.01], view: idView, proj: symProj, viewportW: vpW, viewportH: vpH,
  }).reason, 'ndc_z');
  assert.equal(projectGaussianEwa2D({
    pos: [NaN, 0, -2.0], scale: [0.01, 0.01, 0.01], view: idView, proj: symProj, viewportW: vpW, viewportH: vpH,
  }).reason, 'non_finite');
  assert.equal(projectGaussianEwa2D({
    pos: [0, 0, -2.0], scale: [0.01, 0, 0.01], view: idView, proj: symProj, viewportW: vpW, viewportH: vpH,
  }).reason, 'non_positive_scale');
});

await test('packAvatarTextures: 1024-wide multi-row layout and bit-exact attribute packing', () => {
  const parsed = parseCpg1(encodeCpg1(makeSampleAvatar(1025)));
  const packed = packAvatarTextures(parsed);
  assert.equal(packed.width, AVATAR_TEX_WIDTH);
  assert.equal(packed.height, 2);
  assert.equal(packed.posData.length, 1024 * 2 * 4);
  assert.equal(packed.attrData.length, 1024 * 2 * 4);

  // Check element 0 and element 1024 (row 1, col 0).
  for (const idx of [0, 1024]) {
    const i3 = idx * 3;
    const i4 = idx * 4;
    assert.equal(packed.posData[i4], parsed.positions[i3]);
    assert.equal(packed.scaleData[i4 + 2], parsed.scales[i3 + 2]);
    assert.equal(packed.quatData[i4 + 3], parsed.quats[i4 + 3]);

    const rgbaU = packed.attrData[i4];
    assert.equal(rgbaU & 255, parsed.rgba[i4]);
    assert.equal((rgbaU >>> 8) & 255, parsed.rgba[i4 + 1]);
    assert.equal((rgbaU >>> 16) & 255, parsed.rgba[i4 + 2]);
    assert.equal((rgbaU >>> 24) & 255, parsed.rgba[i4 + 3]);

    const ncU = packed.attrData[i4 + 3];
    assert.equal((ncU & 255) - 128, parsed.normals[i3]);
    assert.equal(((ncU >>> 8) & 255) - 128, parsed.normals[i3 + 1]);
    assert.equal(((ncU >>> 16) & 255) - 128, parsed.normals[i3 + 2]);
    assert.equal((ncU >>> 24) & 255, parsed.confidence[idx]);
  }
  // Padded tail texel has alpha=0 and identity quaternion.
  assert.equal(packed.attrData[1025 * 4], 0);
  assert.equal(packed.quatData[1025 * 4 + 3], 1.0);
});

await test('Avatar3DGSRenderer: mock WebGL2 lifecycle, zero extensions, zero readbacks, hybrid/avatar/XR stereo, dispose', () => {
  // Null-GL safety.
  const nullR = new Avatar3DGSRenderer(null);
  assert.equal(nullR.hasAvatar(), false);
  nullR.render(null, {});
  nullR.dispose();

  const gl = createMockGl();
  const r = new Avatar3DGSRenderer(gl, { useWorker: false });
  assert.equal(r.hasAvatar(), false);
  assert.equal(r.getCount(), 0);
  assert.equal(r.getMeta(), null);

  // Verify VAO setup: loc 0 float quad (div 0), loc 1 uint32 index (div 1).
  assert.deepEqual(gl._state.attribPointers, [
    { loc: 0, size: 2, type: gl.FLOAT, norm: false, stride: 0, offset: 0 },
  ]);
  assert.deepEqual(gl._state.attribIPointers, [
    { loc: 1, size: 1, type: gl.UNSIGNED_INT, stride: 0, offset: 0 },
  ]);
  assert.deepEqual(gl._state.attribDivisors, [
    { loc: 0, div: 0 },
    { loc: 1, div: 1 },
  ]);

  // Rejects > 16 bones.
  const tooMany = makeSampleAvatar(2, { numBones: 17, restBones: [] });
  assert.throws(() => r.loadAvatar(tooMany), /numBones/);

  // Load valid 12-splat avatar.
  const parsed = parseCpg1(encodeCpg1(makeSampleAvatar(12)));
  assert.equal(r.loadAvatar(parsed), true);
  assert.equal(r.hasAvatar(), true);
  assert.equal(r.getCount(), 12);
  assert.equal(r.getMeta().id, 'test-avatar');
  assert.equal(gl._state.extensionCalls.length, 0, 'must require zero WebGL2 extensions');

  // Verify 3x RGBA32F + 1x RGBA32UI NEAREST textures.
  assert.equal(gl._state.texImage2DCalls.length, 4);
  assert.deepEqual(
    gl._state.texImage2DCalls.map((c) => [c.internalFormat, c.format, c.type, c.w, c.h]),
    [
      [gl.RGBA32F, gl.RGBA, gl.FLOAT, 1024, 1],
      [gl.RGBA32F, gl.RGBA, gl.FLOAT, 1024, 1],
      [gl.RGBA32F, gl.RGBA, gl.FLOAT, 1024, 1],
      [gl.RGBA32UI, gl.RGBA_INTEGER, gl.UNSIGNED_INT, 1024, 1],
    ]
  );
  for (const call of gl._state.texImage2DCalls) {
    const pm = gl._state.texParams.get(call.texId);
    assert.equal(pm.get(gl.TEXTURE_MIN_FILTER), gl.NEAREST);
    assert.equal(pm.get(gl.TEXTURE_MAG_FILTER), gl.NEAREST);
    assert.equal(pm.get(gl.TEXTURE_WRAP_S), gl.CLAMP_TO_EDGE);
    assert.equal(pm.get(gl.TEXTURE_WRAP_T), gl.CLAMP_TO_EDGE);
  }

  const fakeFbo = { id: 777 };
  gl.bindFramebuffer(gl.FRAMEBUFFER, fakeFbo);
  const ctx = makeRenderCtx(gl);

  // Mode 'off' and opacity 0 draw nothing.
  r.render(ctx, { mode: 'off' });
  r.render(ctx, { mode: 'avatar', opacity: 0 });
  assert.equal(gl._state.draws.length, 0);

  // Frame 1: auto-sorts synchronously, renders in 'avatar' mode (depthBiasM forced to 0).
  gl._state.getParamCalls = 0;
  gl._state.isEnabledCalls = 0;
  const subBefore = gl._state.bufferSubDataCalls.length;
  r.render(ctx, { mode: 'avatar', depthBiasM: 0.018, colorMode: 'rgb', opacity: 0.9 });
  assert.equal(gl._state.draws.length, 1);
  assert.equal(gl._state.bufferSubDataCalls.length, subBefore + 1, 'frame 1 uploads sorted order');
  assert.equal(gl._state.getParamCalls, 0, 'zero gl.getParameter during render');
  assert.equal(gl._state.isEnabledCalls, 0, 'zero gl.isEnabled during render');

  const d0 = gl._state.draws[0];
  assert.equal(d0.mode, gl.TRIANGLE_STRIP);
  assert.equal(d0.count, 4);
  assert.equal(d0.instanceCount, 12);
  assert.equal(d0.depthTest, true);
  assert.equal(d0.depthFunc, gl.LEQUAL);
  assert.equal(d0.depthMask, false);
  assert.equal(d0.cullFace, false);
  assert.equal(d0.blend, true);
  assert.deepEqual([d0.srcRgb, d0.dstRgb, d0.srcAlpha, d0.dstAlpha], [
    gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA,
  ]);
  assert.deepEqual(d0.boundUnits, [true, true, true, true]);
  assert.equal(d0.uDepthBiasM, 0.0, 'avatar mode ignores hybrid depthBiasM');
  assert.equal(d0.uColorMode, 2);
  assert.equal(d0.uApplyLighting, 1.0);
  assert.equal(d0.uDirectOutput, 0.0);
  approx(d0.uOpacity, 0.9, 1e-6);

  // Verify post-draw state restoration and unbound RGBA32UI unit 3.
  assert.equal(gl._state.fbo, fakeFbo);
  assert.equal(gl._state.depthMask, true);
  assert.equal(gl._state.depthFunc, gl.LESS);
  assert.equal(gl._state.activeTex, 0);
  assert.equal(gl._state.boundTexByUnit.get(3), null);
  assert.equal(gl._state.vao, null);

  // Unchanged frame 2 in 'hybrid' mode: NO extra bufferSubData!
  const subAfter1 = gl._state.bufferSubDataCalls.length;
  r.render(ctx, { mode: 'hybrid', colorMode: 'hologram' });
  assert.equal(gl._state.bufferSubDataCalls.length, subAfter1, 'no bufferSubData when sort unchanged');
  const d1 = gl._state.draws[1];
  approx(d1.uDepthBiasM, DEFAULT_HYBRID_DEPTH_BIAS_M, 1e-6);
  assert.equal(d1.uColorMode, 1);

  // matchColorMode: false forces RGB; lighting: false disables uApplyLighting.
  r.render(ctx, { mode: 'hybrid', depthBiasM: 0.03, colorMode: 'sensor', matchColorMode: false, lighting: false });
  const d2 = gl._state.draws[2];
  approx(d2.uDepthBiasM, 0.03, 1e-6);
  assert.equal(d2.uColorMode, 2);
  assert.equal(d2.uApplyLighting, 0.0);

  // Pose update + WebXR stereo: prepareSort once from mid-eye, render both eyes with directOutput.
  const turned = rotateJoints(DEFAULT_REST_JOINTS, [0, 0, 1, 0, 1, 0, -1, 0, 0], [0.2, 0, -0.1]);
  r.setPose(turned);
  assert.equal(r.getStats().hasPose, true);
  // Empty pose with holdPrevious keeps current pose.
  const pvBefore = r.getStats().poseVersion;
  r.setPose({}, { holdPrevious: true });
  assert.equal(r.getStats().poseVersion, pvBefore);
  assert.equal(r.getStats().hasPose, true);

  const midView = math3d.m4LookAt([0, 1.4, -2.5], [0, 0.9, 0], [0, 1, 0]);
  const leftView = math3d.m4LookAt([0.032, 1.4, -2.5], [0, 0.9, 0], [0, 1, 0]);
  const rightView = math3d.m4LookAt([-0.032, 1.4, -2.5], [0, 0.9, 0], [0, 1, 0]);
  const subBeforeXr = gl._state.bufferSubDataCalls.length;
  assert.equal(r.prepareSort(midView, ctx.captureMat), true);
  assert.equal(gl._state.bufferSubDataCalls.length, subBeforeXr + 1);

  r.render(makeRenderCtx(gl, { view: leftView, isXr: true, directOutput: true, exposure: 1.25 }), { mode: 'hybrid' });
  r.render(makeRenderCtx(gl, { view: rightView, isXr: true, directOutput: true, exposure: 1.25 }), { mode: 'hybrid' });
  assert.equal(gl._state.bufferSubDataCalls.length, subBeforeXr + 1, 'XR stereo must not re-sort/upload per eye');
  assert.equal(gl._state.draws[gl._state.draws.length - 1].uDirectOutput, 1.0);
  approx(gl._state.draws[gl._state.draws.length - 1].uDirectExposure, 1.25, 1e-6);

  // setBoneMatrices & setPose(null) reset.
  r.setBoneMatrices(math3d.m4Translate(1, 2, 3));
  approx(r.getBoneMatrices()[12], 1, 1e-6);
  approx(r.getBoneMatrices()[16], 1, 1e-6); // remaining bones identity
  r.setPose(null);
  assert.equal(r.getStats().hasPose, false);
  approx(r.getBoneMatrices()[12], 0, 1e-6);

  // clear() frees textures immediately; dispose() frees VAO & VBOs with zero leaks.
  r.clear();
  assert.equal(r.hasAvatar(), false);
  assert.equal(gl._state.liveTextures.size, 0);
  r.dispose();
  assert.equal(gl._state.liveBuffers.size, 0);
  assert.equal(gl._state.liveVaos.size, 0);
  disposeCachedRendererPrograms(gl);
  assert.equal(gl._state.livePrograms.size, 0);
});

console.log(`\n${passed} passed, ${failed} failed.`);
if (failed > 0) {
  process.exit(1);
}
