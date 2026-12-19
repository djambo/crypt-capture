// Standalone Node 22 test suite for web/js/protocol/*.js.
// Run: /usr/local/google/home/martinig/.nvm/versions/node/v22.20.0/bin/node tests_js/test_protocol.mjs
// Note: Does NOT import central.preview_server; uses an independent inline
// Python numpy reference for Brown-Conrady / CPV3 / UV parity.

import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';

import {
  MODE_UNBINNED,
  MODE_BINNED,
  k4aProject,
  k4aUnproject,
  nfovIlluminatorValid,
  buildXyTable,
  buildXyTableFromDepth,
  ensureCalibXyTable,
  normalizeSensorCalib,
  k4aCameraToSensorCalib,
  k4aFrameToNormalized,
  decodeK4as,
  K4aDataset,
  renderNormalizedFrameFeed,
  feedCanvasPointToGrid,
  feedGridToCanvasPoint,
  sampleFrameRawViewPoint,
  exportPointsToPly,
} from '../web/js/protocol/k4a_data.js';

import {
  HEADER_BYTES,
  CPV4_HEADER_BYTES,
  FLAG_POS,
  FLAG_RGB,
  FLAG_GRAVITY,
  FLAG_GRID,
  FLAG_UV,
  FLAG_TEXTURE,
  FLAG_V4_HAS_RGB,
  FLAG_V4_HAS_GRAVITY,
  FLAG_V4_COLOR_JPEG,
  FLAG_V4_HAS_TEXTURE,
  FLAG_V4_DEPTH_RVL,
  peekHeader,
  parseFrame,
  CpvScratchPool,
  projectColorUv,
  ensureFrameXyz,
  gravityToCapture,
} from '../web/js/protocol/cpv.js';

import {
  decompressRvl,
  decompressRvlWithStats,
  compressRvl,
} from '../web/js/protocol/rvl.js';

import {
  DEFAULT_BUNDLE_WINDOW_SEC,
  crc32,
  parseCpr1,
  parseCpr2Meta,
  parseCpr2Gop,
  decompressZlibBytes,
  CprPlayer,
} from '../web/js/protocol/cpr.js';

import { DecodeWorkerClient } from '../web/js/protocol/decode_worker.js';

import {
  defaultWsUrl,
  wsUrlToHttpBase,
  RelayClient,
} from '../web/js/protocol/relay_client.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..');
const DATA_DIR = path.join(REPO_ROOT, 'web', 'data');

let passed = 0;
async function test(name, fn) {
  await fn();
  passed++;
  console.log(`  PASS  ${name}`);
}

function assertClose(actual, expected, tol, msg = '') {
  const diff = Math.abs(actual - expected);
  assert.ok(
    Number.isFinite(diff) && diff <= tol,
    `${msg ? msg + ': ' : ''}expected ${actual} ~= ${expected} (diff=${diff}, tol=${tol})`
  );
}

// --- Binary frame builders (independent of parser) -------------------------

function concatBytes(parts) {
  let total = 0;
  for (const p of parts) total += p.byteLength;
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.byteLength;
  }
  return out;
}

function makeHeader(magic, flags, sensorId, frameId, count) {
  const buf = new ArrayBuffer(20);
  const dv = new DataView(buf);
  for (let i = 0; i < 4; i++) dv.setUint8(i, magic.charCodeAt(i));
  dv.setUint32(4, flags, true);
  dv.setUint32(8, sensorId, true);
  dv.setUint32(12, frameId, true);
  dv.setUint32(16, count, true);
  return new Uint8Array(buf);
}

function makeF32(arr) {
  const buf = new ArrayBuffer(arr.length * 4);
  const dv = new DataView(buf);
  for (let i = 0; i < arr.length; i++) dv.setFloat32(i * 4, arr[i], true);
  return new Uint8Array(buf);
}

function makeU16(arr) {
  const buf = new ArrayBuffer(arr.length * 2);
  const dv = new DataView(buf);
  for (let i = 0; i < arr.length; i++) dv.setUint16(i * 2, arr[i], true);
  return new Uint8Array(buf);
}

function makeU32(arr) {
  const buf = new ArrayBuffer(arr.length * 4);
  const dv = new DataView(buf);
  for (let i = 0; i < arr.length; i++) dv.setUint32(i * 4, arr[i], true);
  return new Uint8Array(buf);
}

function makeBitmap(gridW, gridH, indices, dirtyPaddingBits = false) {
  const total = gridW * gridH;
  const len = Math.ceil(total / 8);
  const bits = new Uint8Array(len);
  for (const idx of indices) {
    bits[idx >>> 3] |= 1 << (idx & 7);
  }
  if (dirtyPaddingBits && len > 0 && (total & 7) !== 0) {
    const padMask = (~((1 << (total & 7)) - 1)) & 0xff;
    bits[len - 1] |= padMask;
  }
  return bits;
}

function makeTextureBlock({ format = 0, width, height, crop = [0, 0, 1, 1], data }) {
  const bytes = new Uint8Array(data);
  const hdr = new ArrayBuffer(25);
  const dv = new DataView(hdr);
  dv.setUint8(0, format);
  dv.setUint16(1, width, true);
  dv.setUint16(3, height, true);
  dv.setUint32(5, bytes.byteLength, true);
  dv.setFloat32(9, crop[0], true);
  dv.setFloat32(13, crop[1], true);
  dv.setFloat32(17, crop[2], true);
  dv.setFloat32(21, crop[3], true);
  return concatBytes([new Uint8Array(hdr), bytes]);
}

function buildCpv1({ sensorId = 0, frameId = 0, positions = [], rgb = null, gravity = null, grid = null, uv = null, texture = null }) {
  const count = positions.length / 3;
  const flags =
    FLAG_POS |
    (rgb ? FLAG_RGB : 0) |
    (gravity ? FLAG_GRAVITY : 0) |
    (grid ? FLAG_GRID : 0) |
    (uv ? FLAG_UV : 0) |
    (texture ? FLAG_TEXTURE : 0);
  const parts = [makeHeader('CPV1', flags, sensorId, frameId, count), makeF32(positions)];
  if (rgb) parts.push(new Uint8Array(rgb));
  if (gravity) parts.push(makeF32(gravity));
  if (grid) {
    parts.push(makeU16([grid.width, grid.height]));
    parts.push(makeU32(grid.indices));
  }
  if (uv) parts.push(makeU16(uv));
  if (texture) parts.push(makeTextureBlock(texture));
  return concatBytes(parts);
}

function buildCpv2({ sensorId = 0, frameId = 0, offset = [0, 0, 0], scale = 1, qpos = [], rgb = null, gravity = null, grid = null, uv = null, texture = null, dirtyPaddingBits = false }) {
  const count = qpos.length / 3;
  const flags =
    FLAG_POS |
    (rgb ? FLAG_RGB : 0) |
    (gravity ? FLAG_GRAVITY : 0) |
    (grid ? FLAG_GRID : 0) |
    (uv ? FLAG_UV : 0) |
    (texture ? FLAG_TEXTURE : 0);
  const parts = [
    makeHeader('CPV2', flags, sensorId, frameId, count),
    makeF32([offset[0], offset[1], offset[2], scale]),
    makeU16(qpos),
  ];
  if (rgb) parts.push(new Uint8Array(rgb));
  if (gravity) parts.push(makeF32(gravity));
  if (grid) {
    parts.push(makeU16([grid.width, grid.height]));
    parts.push(makeBitmap(grid.width, grid.height, grid.indices, dirtyPaddingBits));
  }
  if (uv) parts.push(makeU16(uv));
  if (texture) parts.push(makeTextureBlock(texture));
  return concatBytes(parts);
}

function buildCpv3({ sensorId = 0, frameId = 0, stepU = 1, stepV = 1, depthMm = [], rgb = null, gravity = null, grid = null, uv = null, texture = null, dirtyPaddingBits = false }) {
  const count = depthMm.length;
  const flags =
    FLAG_POS |
    (rgb ? FLAG_RGB : 0) |
    (gravity ? FLAG_GRAVITY : 0) |
    (grid ? FLAG_GRID : 0) |
    (uv ? FLAG_UV : 0) |
    (texture ? FLAG_TEXTURE : 0);
  const parts = [
    makeHeader('CPV3', flags, sensorId, frameId, count),
    makeU16([stepU, stepV]),
    makeU16(depthMm),
  ];
  if (rgb) parts.push(new Uint8Array(rgb));
  if (gravity) parts.push(makeF32(gravity));
  if (grid) {
    parts.push(makeU16([grid.width, grid.height]));
    parts.push(makeBitmap(grid.width, grid.height, grid.indices, dirtyPaddingBits));
  }
  if (uv) parts.push(makeU16(uv));
  if (texture) parts.push(makeTextureBlock(texture));
  return concatBytes(parts);
}

function wrapAtOffset(bytes, padBefore, padAfter = 11) {
  const out = new Uint8Array(padBefore + bytes.byteLength + padAfter);
  out.fill(0xaa);
  out.set(bytes, padBefore);
  return out.buffer;
}

function buildCpr1(records, version = 1) {
  const hdr = new ArrayBuffer(8);
  const hdv = new DataView(hdr);
  hdv.setUint32(0, 0x43505231, false);
  hdv.setUint16(4, version, true);
  hdv.setUint16(6, 0, true);
  const parts = [new Uint8Array(hdr)];
  for (const { t, payload } of records) {
    const fh = new ArrayBuffer(12);
    const fdv = new DataView(fh);
    fdv.setFloat64(0, t, true);
    fdv.setUint32(8, payload.byteLength, true);
    parts.push(new Uint8Array(fh), payload);
  }
  return concatBytes(parts).buffer;
}

function makeFakeClock() {
  let nowMs = 1000;
  let nextId = 1;
  const timers = new Map();
  return {
    now: () => nowMs,
    setTimeout(fn, ms) {
      const id = nextId++;
      timers.set(id, { id, fn, at: nowMs + Math.max(0, ms), interval: null });
      return id;
    },
    clearTimeout(id) {
      timers.delete(id);
    },
    setInterval(fn, ms) {
      const id = nextId++;
      const period = Math.max(1, ms);
      timers.set(id, { id, fn, at: nowMs + period, interval: period });
      return id;
    },
    clearInterval(id) {
      timers.delete(id);
    },
    pendingCount() {
      return timers.size;
    },
    advance(ms) {
      const target = nowMs + ms;
      while (true) {
        let earliest = null;
        for (const t of timers.values()) {
          if (t.at <= target && (!earliest || t.at < earliest.at || (t.at === earliest.at && t.id < earliest.id))) {
            earliest = t;
          }
        }
        if (!earliest) break;
        nowMs = earliest.at;
        if (earliest.interval !== null) {
          earliest.at = nowMs + earliest.interval;
        } else {
          timers.delete(earliest.id);
        }
        earliest.fn();
      }
      nowMs = target;
    },
  };
}

function createMockWebSocketClass() {
  const instances = [];
  class MockWebSocket {
    static CONNECTING = 0;
    static OPEN = 1;
    static CLOSING = 2;
    static CLOSED = 3;
    constructor(url) {
      this.url = url;
      this.binaryType = 'blob';
      this.readyState = MockWebSocket.CONNECTING;
      this.sent = [];
      this.onopen = null;
      this.onmessage = null;
      this.onerror = null;
      this.onclose = null;
      this.closed = false;
      instances.push(this);
    }
    send(data) {
      if (this.readyState !== MockWebSocket.OPEN) throw new Error('not open');
      this.sent.push(data);
    }
    close(code = 1000, reason = '') {
      if (this.closed) return;
      this.closed = true;
      this.readyState = MockWebSocket.CLOSED;
      if (this.onclose) this.onclose({ code, reason });
    }
    emitOpen() {
      this.readyState = MockWebSocket.OPEN;
      if (this.onopen) this.onopen({});
    }
    emitText(obj) {
      const data = typeof obj === 'string' ? obj : JSON.stringify(obj);
      if (this.onmessage) this.onmessage({ data });
    }
    emitBinary(ab) {
      if (this.onmessage) this.onmessage({ data: ab });
    }
    emitClose(code = 1006, reason = 'dropped') {
      this.readyState = MockWebSocket.CLOSED;
      this.closed = true;
      if (this.onclose) this.onclose({ code, reason });
    }
    emitError() {
      if (this.onerror) this.onerror(new Error('boom'));
    }
  }
  return { MockWebSocket, instances };
}

function makeMockCanvas(w = 320, h = 288) {
  let lastImageData = null;
  let fillCalls = 0;
  let createCalls = 0;
  const canvas = {
    width: w,
    height: h,
    getContext(type) {
      if (type !== '2d') return null;
      return ctx;
    },
  };
  const ctx = {
    canvas,
    fillStyle: '',
    imageSmoothingEnabled: true,
    createImageData(iw, ih) {
      createCalls++;
      return { width: iw, height: ih, data: new Uint8ClampedArray(iw * ih * 4) };
    },
    putImageData(img) {
      lastImageData = img;
    },
    fillRect() {
      fillCalls++;
    },
  };
  return {
    canvas,
    getLastImageData: () => lastImageData,
    getFillCalls: () => fillCalls,
    getCreateCalls: () => createCalls,
  };
}

// --- Tests -----------------------------------------------------------------

console.log('Running web/js/protocol tests...');

await test('CPV constants and peekHeader', () => {
  assert.equal(HEADER_BYTES, 20);
  assert.equal(FLAG_POS, 1);
  assert.equal(FLAG_RGB, 2);
  assert.equal(FLAG_GRAVITY, 4);
  assert.equal(FLAG_GRID, 8);
  assert.equal(FLAG_UV, 16);
  assert.equal(FLAG_TEXTURE, 32);

  const raw = buildCpv1({ sensorId: 2, frameId: 42, positions: [1, 2, 3] });
  const wrapped = wrapAtOffset(raw, 3, 5);
  const hdr = peekHeader(wrapped, 3, raw.byteLength);
  assert.deepEqual(hdr, {
    magic: 'CPV1',
    flags: FLAG_POS,
    sensorId: 2,
    frameId: 42,
    count: 1,
  });
  // ArrayBufferView input
  const view = new Uint8Array(wrapped, 1, raw.byteLength + 4);
  assert.deepEqual(peekHeader(view, 2, raw.byteLength), hdr);
  // Invalid inputs
  assert.equal(peekHeader(new ArrayBuffer(19)), null);
  assert.equal(peekHeader(wrapped, 3, 10), null);
  assert.equal(peekHeader(wrapped, 999), null);
  assert.equal(peekHeader(wrapped, 3, 9999), null);
  assert.equal(peekHeader(wrapped, 0, 20), null); // 0xaa garbage magic
  assert.equal(peekHeader(null), null);
});

await test('CPV1 full payload, unaligned offsets, copy flag, and count=0', () => {
  const positions = [0.25, -1.5, -2.0, 0.75, 0.5, -1.25, -0.5, 1.0, -3.5];
  const rgb = [255, 10, 20, 30, 200, 40, 50, 60, 240];
  const gravity = [0.0, -0.98, 0.199];
  const grid = { width: 5, height: 3, indices: [1, 7, 14] };
  const uv = [0, 65535, 32768, 16384, 1000, 50000];
  const texBytes = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 1, 2, 3, 0xff, 0xd9]);
  const crop = [0.125, 0.25, 0.75, 0.875];

  const raw = buildCpv1({
    sensorId: 1,
    frameId: 77,
    positions,
    rgb,
    gravity,
    grid,
    uv,
    texture: { format: 0, width: 64, height: 48, crop, data: texBytes },
  });

  for (const pad of [0, 1, 2, 3, 5, 7]) {
    const ab = wrapAtOffset(raw, pad, 9);
    const f = parseFrame(ab, pad, raw.byteLength);
    assert.ok(f, `pad=${pad}`);
    assert.equal(f.kind, 'xyz');
    assert.equal(f.magic, 'CPV1');
    assert.equal(f.sensorId, 1);
    assert.equal(f.frameId, 77);
    assert.equal(f.count, 3);
    assert.equal(f.isDemo, false);
    assert.ok(f.positions instanceof Float32Array);
    assert.deepEqual(Array.from(f.positions), positions);
    if (pad === 0) assert.equal(f.positions.buffer, ab, '4-aligned CPV1 positions should be zero-copy');
    assert.deepEqual(Array.from(f.rgb), rgb);
    assertClose(f.gravity[0], gravity[0], 1e-6);
    assertClose(f.gravity[1], gravity[1], 1e-6);
    assertClose(f.gravity[2], gravity[2], 1e-6);
    assert.equal(f.grid.width, 5);
    assert.equal(f.grid.height, 3);
    assert.ok(f.grid.indices instanceof Uint32Array);
    assert.deepEqual(Array.from(f.grid.indices), grid.indices);
    assert.ok(f.uv instanceof Uint16Array, 'uv must be Uint16Array per CONTRACTS.md');
    assert.deepEqual(Array.from(f.uv), uv);
    assert.equal(f.texture.format, 0);
    assert.equal(f.texture.width, 64);
    assert.equal(f.texture.height, 48);
    assert.deepEqual(f.texture.crop, crop);
    assert.deepEqual(Array.from(f.texture.data), Array.from(texBytes));
  }

  // copy: true detaches from backing buffer
  const ab0 = wrapAtOffset(raw, 0, 0);
  const copied = parseFrame(ab0, 0, raw.byteLength, { copy: true, frameKey: 'custom-1' });
  assert.equal(copied.frameKey, 'custom-1');
  assert.notEqual(copied.positions.buffer, ab0);
  assert.notEqual(copied.rgb.buffer, ab0);
  assert.notEqual(copied.texture.data.buffer, ab0);

  // count = 0 (empty room after bg subtraction)
  const emptyRaw = buildCpv1({
    sensorId: 0,
    frameId: 88,
    positions: [],
    rgb: [],
    gravity: [0, -1, 0],
    grid: { width: 10, height: 8, indices: [] },
    uv: [],
  });
  const ef = parseFrame(wrapAtOffset(emptyRaw, 1), 1, emptyRaw.byteLength);
  assert.ok(ef);
  assert.equal(ef.count, 0);
  assert.equal(ef.positions.length, 0);
  assert.equal(ef.rgb.length, 0);
  assert.deepEqual(ef.gravity, [0, -1, 0]);
  assert.deepEqual(ef.grid, { width: 10, height: 8, indices: new Uint32Array(0) });
  assert.equal(ef.uv.length, 0);
  assert.equal(ef.texture, null);

  // Geometry-only
  const geomRaw = buildCpv1({ sensorId: 3, frameId: 1, positions: [1, 2, 3] });
  const gf = parseFrame(geomRaw);
  assert.equal(gf.rgb, null);
  assert.equal(gf.gravity, null);
  assert.equal(gf.grid, null);
  assert.equal(gf.uv, null);
  assert.equal(gf.texture, null);
});

await test('CPV2 quantized positions, bitmap padding, unaligned offsets, and count=0', () => {
  const offset = [-1.5, 0.25, -4.0];
  const scale = 0.0001;
  const qpos = [0, 1000, 20000, 65535, 500, 12345, 100, 200, 300];
  const rgb = [1, 2, 3, 4, 5, 6, 7, 8, 9];
  // 5x3 = 15 cells (not a multiple of 8): bit 15 is a dirty padding bit and must be ignored.
  const grid = { width: 5, height: 3, indices: [0, 8, 14] };
  const uv = [100, 200, 300, 400, 500, 600];
  const tex = { format: 0, width: 32, height: 16, crop: [0.2, 0.1, 0.9, 0.8], data: [9, 8, 7, 6] };

  const raw = buildCpv2({
    sensorId: 2,
    frameId: 9,
    offset,
    scale,
    qpos,
    rgb,
    gravity: [0.1, -0.9, 0.2],
    grid,
    uv,
    texture: tex,
    dirtyPaddingBits: true,
  });

  for (const pad of [0, 1, 2, 3]) {
    const ab = wrapAtOffset(raw, pad);
    const f = parseFrame(ab, pad, raw.byteLength);
    assert.ok(f, `pad=${pad}`);
    assert.equal(f.kind, 'xyz');
    assert.equal(f.magic, 'CPV2');
    assert.equal(f.count, 3);
    for (let i = 0; i < 9; i++) {
      assertClose(f.positions[i], qpos[i] * scale + offset[i % 3], 1e-6, `pos[${i}]`);
    }
    assert.deepEqual(Array.from(f.rgb), rgb);
    assert.deepEqual(Array.from(f.grid.indices), [0, 8, 14]);
    assert.deepEqual(Array.from(f.uv), uv);
    assertClose(f.texture.crop[0], 0.2, 1e-6);
    assertClose(f.texture.crop[3], 0.8, 1e-6);
    assert.deepEqual(Array.from(f.texture.data), [9, 8, 7, 6]);
  }

  // count = 0 with quant block (scale = 1)
  const emptyRaw = buildCpv2({
    sensorId: 0,
    frameId: 10,
    offset: [0, 0, 0],
    scale: 1,
    qpos: [],
    grid: { width: 5, height: 3, indices: [] },
  });
  const ef = parseFrame(wrapAtOffset(emptyRaw, 3), 3, emptyRaw.byteLength);
  assert.ok(ef);
  assert.equal(ef.count, 0);
  assert.equal(ef.positions.length, 0);
  assert.equal(ef.grid.indices.length, 0);
});

await test('CPV3 depth + stepU/stepV > 1 + single-pass u/v/indices + texture crop + count=0', () => {
  // 7x5 = 35 cells (non-multiple of 8), with multi-row empty jump from row 0 to row 3 and row 4.
  const gridW = 7;
  const gridH = 5;
  const indices = [0, 6, 22, 34]; // (0,0), (6,0), (1,3), (6,4)
  const depthMm = [1200, 1500, 2345, 3100];
  const rgb = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
  const crop = [0.1, 0.2, 0.8, 0.95];
  const texData = [0xff, 0xd8, 0x42, 0xff, 0xd9];

  const raw = buildCpv3({
    sensorId: 4,
    frameId: 123,
    stepU: 2,
    stepV: 3,
    depthMm,
    rgb,
    gravity: [0.0, -1.0, 0.0],
    grid: { width: gridW, height: gridH, indices },
    texture: { format: 0, width: 128, height: 96, crop, data: texData },
    dirtyPaddingBits: true,
  });

  for (const pad of [0, 1, 2, 3, 5]) {
    const ab = wrapAtOffset(raw, pad);
    const f = parseFrame(ab, pad, raw.byteLength);
    assert.ok(f, `pad=${pad}`);
    assert.equal(f.kind, 'depth');
    assert.equal(f.magic, 'CPV3');
    assert.equal(f.sensorId, 4);
    assert.equal(f.frameId, 123);
    assert.equal(f.count, 4);
    assert.equal(f.gridW, 7);
    assert.equal(f.gridH, 5);
    assert.equal(f.stepU, 2);
    assert.equal(f.stepV, 3);
    assert.deepEqual(Array.from(f.indices), indices);
    assert.deepEqual(Array.from(f.u), [0, 6, 1, 6]);
    assert.deepEqual(Array.from(f.v), [0, 0, 3, 4]);
    assert.deepEqual(Array.from(f.depthMm), depthMm);
    assert.deepEqual(Array.from(f.rgb), rgb);
    assert.equal(f.noiseDeltaMm, null);
    assert.equal(f.ir16, null);
    assert.equal(f.flags, null);
    assert.equal(f.normals, null);
    assert.equal(f.uv, null);
    assert.equal(f.isDemo, false);
    assert.deepEqual(f.gravity, [0, -1, 0]);
    assert.equal(f.texture.width, 128);
    assert.equal(f.texture.height, 96);
    for (let i = 0; i < 4; i++) assertClose(f.texture.crop[i], crop[i], 1e-6);
    assert.deepEqual(Array.from(f.texture.data), texData);
  }

  // If FLAG_UV is present on CPV3, parser skips it cleanly and still parses texture; uv stays null.
  const withUv = buildCpv3({
    stepU: 1,
    stepV: 1,
    depthMm: [1000],
    grid: { width: 2, height: 2, indices: [3] },
    uv: [111, 222],
    texture: { format: 0, width: 8, height: 8, crop: [0, 0, 1, 1], data: [1, 2] },
  });
  const fuv = parseFrame(withUv);
  assert.ok(fuv);
  assert.equal(fuv.uv, null);
  assert.deepEqual(Array.from(fuv.texture.data), [1, 2]);

  // count = 0 with and without FLAG_GRID
  const emptyWithGrid = buildCpv3({
    sensorId: 0,
    frameId: 5,
    stepU: 2,
    stepV: 2,
    depthMm: [],
    grid: { width: 16, height: 12, indices: [] },
  });
  const e1 = parseFrame(emptyWithGrid);
  assert.ok(e1);
  assert.equal(e1.count, 0);
  assert.equal(e1.gridW, 16);
  assert.equal(e1.u.length, 0);
  assert.equal(e1.v.length, 0);
  assert.equal(e1.indices.length, 0);
  assert.equal(e1.depthMm.length, 0);

  const emptyNoGrid = buildCpv3({ sensorId: 0, frameId: 6, depthMm: [] });
  const e2 = parseFrame(emptyNoGrid);
  assert.ok(e2);
  assert.equal(e2.count, 0);
  assert.equal(e2.gridW, 0);
});

await test('CPV truncated and malformed buffers return null (or throw when strict)', () => {
  const full1 = buildCpv1({
    positions: [1, 2, 3],
    rgb: [1, 2, 3],
    gravity: [0, -1, 0],
    grid: { width: 4, height: 4, indices: [2] },
    uv: [10, 20],
    texture: { format: 0, width: 4, height: 4, crop: [0, 0, 1, 1], data: [9, 9, 9] },
  });
  for (let cut = 0; cut < full1.byteLength; cut++) {
    assert.equal(parseFrame(full1.buffer, 0, cut), null, `CPV1 cut=${cut}`);
    assert.throws(() => parseFrame(full1.buffer, 0, cut, { strict: true }));
  }

  const full3 = buildCpv3({
    depthMm: [1000, 2000],
    rgb: [1, 2, 3, 4, 5, 6],
    gravity: [0, -1, 0],
    grid: { width: 4, height: 4, indices: [1, 5] },
    texture: { format: 0, width: 2, height: 2, crop: [0, 0, 1, 1], data: [7, 8] },
  });
  for (let cut = 0; cut < full3.byteLength; cut++) {
    assert.equal(parseFrame(full3.buffer, 0, cut), null, `CPV3 cut=${cut}`);
  }

  // Bitmap popcount mismatch (too few and too many bits)
  const badLow = buildCpv3({ depthMm: [1000, 2000], grid: { width: 4, height: 4, indices: [1] } });
  assert.equal(parseFrame(badLow), null);
  assert.throws(() => parseFrame(badLow, 0, undefined, { strict: true }), /popcount/);

  const badHigh = buildCpv3({ depthMm: [1000], grid: { width: 4, height: 4, indices: [1, 2] } });
  assert.equal(parseFrame(badHigh), null);

  // stepU = 0
  const badStep = buildCpv3({ stepU: 0, stepV: 1, depthMm: [1000], grid: { width: 2, height: 2, indices: [0] } });
  assert.equal(parseFrame(badStep), null);

  // Non-empty CPV3 missing FLAG_GRID
  const noGrid = buildCpv3({ depthMm: [1000] });
  assert.equal(parseFrame(noGrid), null);

  // Overflow-safe 65535x65535 grid header in CPV2
  const hugeGrid = concatBytes([
    makeHeader('CPV2', FLAG_POS | FLAG_GRID, 0, 0, 0),
    makeF32([0, 0, 0, 1]),
    makeU16([65535, 65535]),
  ]);
  assert.equal(parseFrame(hugeGrid), null);
  assert.throws(() => parseFrame(hugeGrid, 0, undefined, { strict: true }), /Truncated CPV2 grid bitmap/);
});

const calibration = JSON.parse(fs.readFileSync(path.join(DATA_DIR, 'calibration.json'), 'utf8'));

await test('Brown-Conrady buildXyTableFromDepth on real k4a calibration.json (14-param p2/p1 order)', () => {
  for (let ci = 0; ci < calibration.cameras.length; ci++) {
    const cam = calibration.cameras[ci];
    const ref = calibration.xy_table_reference[ci];
    const modeCal = cam.modes[MODE_UNBINNED];
    const sdkTable = buildXyTable(modeCal);
    assert.equal(sdkTable.validCount, ref.valid_pixels, `cam ${cam.id} validCount`);
    for (const s of ref.samples) {
      const o4 = (s.v * sdkTable.width + s.u) * 4;
      assert.equal(sdkTable.xy[o4 + 2], s.valid, `cam ${cam.id} (${s.u},${s.v}) valid`);
      if (s.valid) {
        assertClose(sdkTable.xy[o4], s.x, 1e-6, `cam ${cam.id} (${s.u},${s.v}) x`);
        assertClose(sdkTable.xy[o4 + 1], s.y, 1e-6, `cam ${cam.id} (${s.u},${s.v}) y`);
      }
    }

    // OpenCV-ordered SensorCalib.depth with applyNfovMask: true
    const sc = k4aCameraToSensorCalib(cam, MODE_UNBINNED, ci);
    assert.equal(sc.depth.dist[2], modeCal.parameters.p1, 'dist[2] must be p1');
    assert.equal(sc.depth.dist[3], modeCal.parameters.p2, 'dist[3] must be p2');
    assert.equal(sc.depth.applyNfovMask, true);

    const fromDepth = buildXyTableFromDepth(sc.depth);
    assert.equal(fromDepth.validCount, ref.valid_pixels);
    assert.ok(fromDepth.maxReprojErrPx < 1e-4, `maxReprojErrPx=${fromDepth.maxReprojErrPx}`);

    // Verify exact forward reprojection of stored Float32Array rays (sampled every 4 px + corners)
    let maxF32Err = 0;
    for (let v = 0; v < fromDepth.height; v += 4) {
      for (let u = 0; u < fromDepth.width; u += 4) {
        const o4 = (v * fromDepth.width + u) * 4;
        if (fromDepth.xy[o4 + 2] === 0) continue;
        const proj = k4aProject(modeCal, fromDepth.xy[o4], fromDepth.xy[o4 + 1]);
        assert.ok(proj.valid);
        const err = Math.hypot(proj.u - u, proj.v - v);
        if (err > maxF32Err) maxF32Err = err;
      }
    }
    assert.ok(maxF32Err < 1e-4, `cam ${cam.id} f32 maxF32Err=${maxF32Err}`);

    // Verify k4aUnproject matches
    const up = k4aUnproject(modeCal, 120, 100);
    assert.ok(up.valid);
    assertClose(up.x, fromDepth.xy[(100 * 640 + 120) * 4], 1e-6);

    // Same NFOV intrinsics with applyNfovMask: false must keep corners valid!
    const unmasked = buildXyTableFromDepth({ ...sc.depth, applyNfovMask: false });
    assert.equal(unmasked.xy[2], 1, 'corner (0,0) valid when applyNfovMask=false');
    assert.equal(unmasked.xy[(10 * 640 + 10) * 4 + 2], 1, '(10,10) valid when applyNfovMask=false');
    assert.equal(fromDepth.xy[(10 * 640 + 10) * 4 + 2], 0, '(10,10) masked when applyNfovMask=true');
    assert.ok(unmasked.maxReprojErrPx < 1e-4, `unmasked maxReprojErrPx=${unmasked.maxReprojErrPx}`);
  }
  assert.equal(nfovIlluminatorValid(0, 0, 320, 288, 640, 576), true);
  assert.equal(nfovIlluminatorValid(0, 0, 0, 0, 640, 576), false);
});

await test('Brown-Conrady buildXyTableFromDepth on OpenCV 8-param WFOV-like & 16:9 grids + edge cases', () => {
  // Strongly distorted, invertible 8-param WFOV-like 256x256 grid (asymmetric p1/p2 + non-zero codx/cody).
  const wfov = {
    w: 256,
    h: 256,
    fx: 190.5,
    fy: 191.2,
    cx: 127.4,
    cy: 128.8,
    // [k1, k2, p1, p2, k3, k4, k5, k6]
    dist: [0.35, 0.04, 0.0035, -0.0022, 0.002, 0.62, 0.09, 0.004],
    codx: 0.01,
    cody: -0.008,
    applyNfovMask: false,
  };
  const wt = buildXyTableFromDepth(wfov);
  assert.ok(wt);
  assert.equal(wt.width, 256);
  assert.equal(wt.height, 256);
  assert.equal(wt.xy.length, 256 * 256 * 4);
  assert.equal(wt.validCount, 256 * 256, 'all WFOV pixels including corners must be valid');
  assert.ok(wt.maxReprojErrPx < 1e-4, `wfov maxReprojErrPx=${wt.maxReprojErrPx}`);

  // Check all 4 corners explicitly + full-grid forward projection error of stored float32 rays.
  for (const [u, v] of [[0, 0], [255, 0], [0, 255], [255, 255]]) {
    const o4 = (v * 256 + u) * 4;
    assert.equal(wt.xy[o4 + 2], 1, `corner (${u},${v}) must be valid`);
    assert.equal(wt.xy[o4 + 3], 0);
  }
  let maxErr = 0;
  for (let v = 0; v < 256; v++) {
    for (let u = 0; u < 256; u++) {
      const o4 = (v * 256 + u) * 4;
      const pr = k4aProject(wfov, wt.xy[o4], wt.xy[o4 + 1]);
      const err = Math.hypot(pr.u - u, pr.v - v);
      if (err > maxErr) maxErr = err;
    }
  }
  assert.ok(maxErr < 1e-4, `wfov stored f32 maxErr=${maxErr}`);

  // Confirm p1/p2 order matters (swapping p1 and p2 causes large reprojection error).
  const swapped = { ...wfov, dist: [0.35, 0.04, -0.0022, 0.0035, 0.002, 0.62, 0.09, 0.004] };
  const prSwap = k4aProject(swapped, wt.xy[0], wt.xy[1]);
  assert.ok(Math.hypot(prSwap.u - 0, prSwap.v - 0) > 1.0, 'p1/p2 swap must be detectable');

  // 16:9 color-like grid (320x180) with pinhole (all-zero dist)
  const colorGrid = buildXyTableFromDepth({
    w: 320, h: 180, fx: 200, fy: 200, cx: 160, cy: 90, dist: [0, 0, 0, 0, 0, 0, 0, 0],
  });
  assert.equal(colorGrid.validCount, 320 * 180);
  assertClose(colorGrid.xy[0], -160 / 200, 1e-6);
  assertClose(colorGrid.xy[1], -90 / 200, 1e-6);

  // Safe null on w <= 0 or h <= 0
  assert.equal(buildXyTableFromDepth({ w: 0, h: 576, fx: 500, fy: 500, cx: 320, cy: 288 }), null);
  assert.equal(buildXyTableFromDepth({ w: 640, h: -1, fx: 500, fy: 500, cx: 320, cy: 288 }), null);
  assert.equal(buildXyTableFromDepth(null), null);

  // NaN / zero focal length -> valid = 0
  const badFx = buildXyTableFromDepth({ w: 4, h: 4, fx: 0, fy: 100, cx: 2, cy: 2, dist: [] });
  assert.equal(badFx.validCount, 0);
  assert.equal(badFx.xy[2], 0);
  const badDist = buildXyTableFromDepth({ w: 4, h: 4, fx: 100, fy: 100, cx: 2, cy: 2, dist: [NaN] });
  assert.equal(badDist.validCount, 0);
});

await test('normalizeSensorCalib and ensureCalibXyTable cache reuse & invalidation', () => {
  const msg = {
    type: 'sensor_calib',
    sensor: 1,
    depth: { w: 32, h: 24, fx: 25, fy: 25, cx: 16, cy: 12, dist: [0.1, -0.02, 0.001, -0.001, 0, 0.05, 0, 0] },
    extrinsic: { R: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], t: [0.03, 0, 0] },
    rig: null,
    color: null,
  };
  const c1 = normalizeSensorCalib(msg);
  assert.equal(c1.sensorId, 1);
  assert.equal(c1.depth.applyNfovMask, false);
  assert.equal(c1.extrinsic.R.length, 9);
  assert.equal(c1.xyTable, undefined);

  const tbl = ensureCalibXyTable(c1);
  assert.ok(tbl);
  assert.equal(c1.xyTable, tbl);
  assert.equal(ensureCalibXyTable(c1), tbl);

  // Updating rig/color without changing depth intrinsics reuses xyTable!
  const c2 = normalizeSensorCalib(
    {
      ...msg,
      rig: { R: [0, 0, 1, 0, 1, 0, -1, 0, 0], t: [1, 1.2, 2] },
      color: { w: 64, h: 48, fx: 50, fy: 50, cx: 32, cy: 24, dist: [0.01], R: [1, 0, 0, 0, 1, 0, 0, 0, 1], t: [-0.03, 0, 0] },
    },
    c1
  );
  assert.equal(c2.key, c1.key);
  assert.equal(c2.xyTable, tbl, 'xyTable must be reused when key matches');
  assert.equal(c2.color.dist.length, 8);

  // Changing fx invalidates xyTable
  const c3 = normalizeSensorCalib({ ...msg, depth: { ...msg.depth, fx: 26 } }, c2);
  assert.notEqual(c3.key, c2.key);
  assert.equal(c3.xyTable, undefined);

  // w=0 before first frame
  const c0 = normalizeSensorCalib({ ...msg, depth: { ...msg.depth, w: 0, h: 0 } });
  assert.equal(ensureCalibXyTable(c0), null);
});

await test('Parity of ensureFrameXyz + projectColorUv + CPV3 wire vs independent Python numpy reference', () => {
  const pyScript = `
import base64, json, math, struct
import numpy as np

def rot_xyz(rx, ry, rz):
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]], dtype=np.float64)
    Ry = np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]], dtype=np.float64)
    Rz = np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]], dtype=np.float64)
    return Rz @ Ry @ Rx

W, H = 64, 48
fx, fy, cx, cy = 52.3, 51.9, 31.4, 24.7
dist = [0.28, 0.015, 0.0021, -0.0017, -0.0005, 0.45, 0.06, -0.001]
k1, k2, p1, p2, k3, k4, k5, k6 = dist

# Exact iterative undistortion (60 iters in float64)
uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
xd = (uu - cx) / fx
yd = (vv - cy) / fy
x, y = xd.copy(), yd.copy()
for _ in range(60):
    r2 = x*x + y*y
    rad = (1 + r2*(k1 + r2*(k2 + r2*k3))) / (1 + r2*(k4 + r2*(k5 + r2*k6)))
    dx = 2*p1*x*y + p2*(r2 + 2*x*x)
    dy = p1*(r2 + 2*y*y) + 2*p2*x*y
    x = (xd - dx) / rad
    y = (yd - dy) / rad

# Verify forward reprojection of numpy reference
r2 = x*x + y*y
rad = (1 + r2*(k1 + r2*(k2 + r2*k3))) / (1 + r2*(k4 + r2*(k5 + r2*k6)))
pu = (x*rad + 2*p1*x*y + p2*(r2 + 2*x*x))*fx + cx
pv = (y*rad + p1*(r2 + 2*y*y) + 2*p2*x*y)*fy + cy
assert np.max(np.hypot(pu - uu, pv - vv)) < 1e-9

depth = np.zeros((H, W), dtype=np.uint16)
pts_rc = [(0, 0, 1250), (3, 4, 1800), (12, 20, 2150), (24, 30, 950), (33, 52, 3100), (45, 62, 2400)]
for r, c, z in pts_rc:
    depth[r, c] = z

step_u, step_v = 2, 3
sub = depth[::step_v, ::step_u]
gh, gw = sub.shape
mask = sub != 0
dvals = sub[mask].astype(np.uint16)
indices = np.flatnonzero(mask).astype(np.uint32)
rgb = np.array([[i*30 % 255, (i*70+10) % 255, (i*110+20) % 255] for i in range(len(dvals))], dtype=np.uint8)

R_ext = rot_xyz(0.08, -0.05, 0.03)
t_ext = np.array([0.032, -0.004, 0.006], dtype=np.float64)
R_rig = rot_xyz(-0.22, 0.95, 0.11)
t_rig = np.array([-1.25, 1.32, 1.78], dtype=np.float64)

c_W, c_H = 1280, 720
c_fx, c_fy, c_cx, c_cy = 610.5, 611.2, 638.0, 362.5
c_dist = [0.09, -0.04, 0.0008, -0.0012, 0.01, 0.02, -0.005, 0.001]
R_d2c = rot_xyz(0.067, -0.003, 0.001)
t_d2c = np.array([-0.0319, -0.0025, 0.0036], dtype=np.float64)
crop = [0.15, 0.10, 0.82, 0.90]

rx = x[::step_v, ::step_u][mask]
ry = y[::step_v, ::step_u][mask]
zm = dvals.astype(np.float64) * 0.001
p_grid = np.column_stack([rx * zm, ry * zm, zm])
p_depth = p_grid @ R_ext.T + t_ext
p_view = np.column_stack([p_depth[:, 0], -p_depth[:, 1], -p_depth[:, 2]])
p_cap = p_view @ R_rig.T + t_rig

# Forward color UV + crop remap
pc = p_depth @ R_d2c.T + t_d2c
xn = pc[:, 0] / pc[:, 2]
yn = pc[:, 1] / pc[:, 2]
cr2 = xn*xn + yn*yn
ck1, ck2, cp1, cp2, ck3, ck4, ck5, ck6 = c_dist
crad = (1 + ck1*cr2 + ck2*cr2**2 + ck3*cr2**3) / (1 + ck4*cr2 + ck5*cr2**2 + ck6*cr2**3)
cxd = xn*crad + 2*cp1*xn*yn + cp2*(cr2 + 2*xn*xn)
cyd = yn*crad + cp1*(cr2 + 2*yn*yn) + 2*cp2*xn*yn
cu = np.clip((c_fx * cxd + c_cx) / c_W, 0.0, 1.0)
cv = np.clip((c_fy * cyd + c_cy) / c_H, 0.0, 1.0)
cu_crop = np.clip((cu - crop[0]) / (crop[2] - crop[0]), 0.0, 1.0)
cv_crop = np.clip((cv - crop[1]) / (crop[3] - crop[1]), 0.0, 1.0)

g_view = np.array([0.05, -0.97, -0.2379], dtype=np.float64)
g_view /= np.linalg.norm(g_view)
g_cap = R_rig @ g_view

# Pack CPV3 binary message
flags = 0x01 | 0x02 | 0x04 | 0x08 | 0x20
tex_bytes = b"\\xff\\xd8fakejpeg\\xff\\xd9"
bmask = np.zeros(gw * gh, dtype=np.uint8)
bmask[indices] = 1
packed_bits = np.packbits(bmask, bitorder="little").tobytes()
msg = b"".join([
    struct.pack("<4sIIII", b"CPV3", flags, 2, 17, len(dvals)),
    struct.pack("<HH", step_u, step_v),
    dvals.astype("<u2").tobytes(),
    rgb.tobytes(),
    g_view.astype("<f4").tobytes(),
    struct.pack("<HH", gw, gh),
    packed_bits,
    struct.pack("<BHHIffff", 0, 320, 240, len(tex_bytes), *crop),
    tex_bytes,
])

print(json.dumps({
    "cpv3_b64": base64.b64encode(msg).decode("ascii"),
    "calib": {
        "type": "sensor_calib",
        "sensor": 2,
        "depth": {"w": W, "h": H, "fx": fx, "fy": fy, "cx": cx, "cy": cy, "dist": dist},
        "extrinsic": {"R": R_ext.reshape(-1).tolist(), "t": t_ext.tolist()},
        "rig": {"R": R_rig.reshape(-1).tolist(), "t": t_rig.tolist()},
        "color": {"w": c_W, "h": c_H, "fx": c_fx, "fy": c_fy, "cx": c_cx, "cy": c_cy,
                  "dist": c_dist, "R": R_d2c.reshape(-1).tolist(), "t": t_d2c.tolist()},
    },
    "crop": crop,
    "p_depth": p_depth.tolist(),
    "p_cap": p_cap.tolist(),
    "uv_crop": np.column_stack([cu_crop, cv_crop]).tolist(),
    "g_cap": g_cap.tolist(),
}))
`;
  const out = execFileSync('python3', ['-'], { input: pyScript, encoding: 'utf8' });
  const ref = JSON.parse(out);
  const rawBytes = Uint8Array.from(Buffer.from(ref.cpv3_b64, 'base64'));
  const ab = wrapAtOffset(rawBytes, 3, 7); // unaligned slice
  const frame = parseFrame(ab, 3, rawBytes.byteLength, { strict: true });
  const calib = normalizeSensorCalib(ref.calib);

  // Reuse oversized outPositions buffer
  const scratch = new Float32Array(100);
  const xyz = ensureFrameXyz(frame, calib, { outPositions: scratch });
  assert.ok(xyz);
  assert.equal(xyz.count, ref.p_cap.length);
  assert.equal(xyz.positions.buffer, scratch.buffer, 'should reuse outPositions buffer');
  assert.equal(xyz.positions.length, xyz.count * 3);
  assert.ok(xyz.uv instanceof Uint16Array);

  // Also test bare Float32Array 3rd arg (CONTRACTS.md shorthand)
  const xyzBare = ensureFrameXyz(frame, calib, scratch);
  assert.equal(xyzBare.positions.buffer, scratch.buffer);

  for (let i = 0; i < xyz.count; i++) {
    for (let c = 0; c < 3; c++) {
      assertClose(xyz.positions[i * 3 + c], ref.p_cap[i][c], 2e-6, `p_cap[${i}][${c}]`);
    }
    const [u, v] = projectColorUv(ref.p_depth[i], calib.color, ref.crop);
    assertClose(u, ref.uv_crop[i][0], 1e-12, `projectColorUv u[${i}]`);
    assertClose(v, ref.uv_crop[i][1], 1e-12, `projectColorUv v[${i}]`);
    // Quantized Uint16 UV from ensureFrameXyz (includes float32 ray + crop rounding)
    assert.ok(Math.abs(xyz.uv[i * 2] - Math.round(ref.uv_crop[i][0] * 65535)) <= 1);
    assert.ok(Math.abs(xyz.uv[i * 2 + 1] - Math.round(ref.uv_crop[i][1] * 65535)) <= 1);
  }

  // Gravity rotated by rig.R for CPV3, untouched for CPV1/CPV2
  for (let c = 0; c < 3; c++) {
    assertClose(xyz.gravity[c], ref.g_cap[c], 1e-6, `g_cap[${c}]`);
  }
  const cpv1Frame = parseFrame(buildCpv1({ positions: [0, 0, -1], gravity: [0.1, -0.9, 0.2] }));
  const g1 = gravityToCapture(cpv1Frame, calib);
  assertClose(g1[0], 0.1, 1e-6);
  assertClose(g1[1], -0.9, 1e-6);
  assertClose(g1[2], 0.2, 1e-6);

  // Missing calib returns null for non-empty CPV3, empty result for count=0
  assert.equal(ensureFrameXyz(frame, null), null);
  const emptyCpv3 = parseFrame(buildCpv3({ depthMm: [], grid: { width: 4, height: 4, indices: [] } }));
  const emptyXyz = ensureFrameXyz(emptyCpv3, null);
  assert.equal(emptyXyz.count, 0);
  assert.equal(emptyXyz.positions.length, 0);
});

let sharedDataset = null;

await test('decodeK4as on real walk_nfov_unbinned.k4as.gz + k4aCameraToSensorCalib + k4aFrameToNormalized', async () => {
  const gz = fs.readFileSync(path.join(DATA_DIR, 'walk_nfov_unbinned.k4as.gz'));
  const raw = zlib.gunzipSync(gz);
  const decoded = decodeK4as(raw);
  assert.equal(decoded.version, 1);
  assert.equal(decoded.nFrames, 32);
  assert.equal(decoded.nCams, 3);
  assert.equal(decoded.width, 640);
  assert.equal(decoded.height, 576);

  let totalPts = 0;
  for (let fi = 0; fi < decoded.nFrames; fi++) {
    for (let ci = 0; ci < decoded.nCams; ci++) {
      totalPts += decoded.frames[fi][ci].count;
    }
  }
  const avgPts = totalPts / decoded.nFrames;
  assert.ok(avgPts > 70000 && avgPts < 72500, `expected ~71k avg pts/frame, got ${avgPts}`);

  const dataset = new K4aDataset(calibration, decoded);
  sharedDataset = dataset;

  let maxWorldErr = 0;
  for (const mode of [MODE_UNBINNED, MODE_BINNED]) {
    for (let ci = 0; ci < 3; ci++) {
      const cam = calibration.cameras[ci];
      const calib = k4aCameraToSensorCalib(cam, mode, ci, dataset);
      assert.equal(calib.xyTable, dataset.getXyTable(mode, ci), 'reuses dataset xyTable');
      assert.equal(calib.depth.applyNfovMask, true);

      const nf = k4aFrameToNormalized(dataset, 5, ci, mode);
      const nfAgain = k4aFrameToNormalized(dataset, 5, ci, mode);
      assert.equal(nf, nfAgain, 'cached per (frameIdx, camIdx, mode)');
      assert.equal(nf.kind, 'depth');
      assert.equal(nf.magic, 'K4AS');
      assert.equal(nf.isDemo, true);
      assert.equal(nf.stepU, 1);
      assert.equal(nf.stepV, 1);
      assert.equal(nf.indices.length, nf.count);

      // Verify ascending indices and depth-optical unit normals (nz <= 0)
      for (let i = 1; i < nf.count; i++) {
        assert.ok(nf.indices[i] > nf.indices[i - 1], 'indices must be strictly ascending');
      }
      for (let i = 0; i < nf.count; i += 17) {
        const nx = nf.normals[i * 3];
        const ny = nf.normals[i * 3 + 1];
        const nz = nf.normals[i * 3 + 2];
        assert.ok(nz <= 0, `expected depth-optical nz <= 0, got ${nz}`);
        assertClose(Math.hypot(nx, ny, nz), 1.0, 1e-5, 'unit normal');
      }

      // Compare ensureFrameXyz against K4aDataset.exportFusedPly (exact world positions)
      const activeCams = [ci === 0, ci === 1, ci === 2];
      const plyBlob = dataset.exportFusedPly(mode, 5, {
        noiseScale: 1.0,
        flyingPixels: false,
        activeCams,
      });
      const plyBuf = new Uint8Array(await plyBlob.arrayBuffer());
      const marker = Buffer.from('end_header\n');
      const hdrEnd = Buffer.from(plyBuf).indexOf(marker) + marker.length;
      const plyCount = (plyBuf.byteLength - hdrEnd) / 18;
      const dv = new DataView(plyBuf.buffer, plyBuf.byteOffset + hdrEnd);

      const xyz = ensureFrameXyz(nf, calib, { noiseScale: 1.0, skipFlying: true });
      assert.equal(xyz.count, plyCount, `mode=${mode} cam=${ci} skipFlying count`);
      assert.equal(xyz.rgb.length, xyz.count * 3);
      assert.equal(xyz.grid.indices.length, xyz.count);

      for (let i = 0; i < xyz.count; i++) {
        const off = i * 18;
        const wx = dv.getFloat32(off, true);
        const wy = dv.getFloat32(off + 4, true);
        const wz = dv.getFloat32(off + 8, true);
        const err = Math.hypot(
          xyz.positions[i * 3] - wx,
          xyz.positions[i * 3 + 1] - wy,
          xyz.positions[i * 3 + 2] - wz
        );
        if (err > maxWorldErr) maxWorldErr = err;
        assert.equal(xyz.rgb[i * 3], dv.getUint8(off + 12));
        assert.equal(xyz.rgb[i * 3 + 1], dv.getUint8(off + 13));
        assert.equal(xyz.rgb[i * 3 + 2], dv.getUint8(off + 14));
      }
    }
  }
  assert.ok(maxWorldErr < 1e-4, `maxWorldErr=${maxWorldErr} m`);

  // Verify preserved K4aDataset helpers
  const errBc = dataset.computeFrameErrorMm(MODE_UNBINNED, 0, { noiseScale: 0 });
  assert.equal(errBc.rmsMm, 0);
  const errPin = dataset.computeFrameErrorMm(MODE_UNBINNED, 0, { unprojection: 'pinhole', noiseScale: 0 });
  assert.ok(errPin.rmsMm > 10, `expected pinhole RMS > 10mm, got ${errPin.rmsMm}`);
  const floor = dataset.getFloorTemplate(0, 8);
  assert.ok(floor.count > 100);
  const dg = dataset.getDepthGrid(MODE_BINNED, 0, 0);
  assert.equal(dg.length, 320 * 288);
  console.log(`        (K4AS avg=${avgPts.toFixed(1)} pts/frame, maxWorldErr=${maxWorldErr.toExponential(2)} m)`);
});

await test('renderNormalizedFrameFeed for K4AS, live CPV3 (IR luminance fallback), and CPV1', () => {
  const mock = makeMockCanvas(320, 288);
  const k4aFrame = k4aFrameToNormalized(sharedDataset, 0, 0, MODE_UNBINNED);
  const rDemo = renderNormalizedFrameFeed(mock.canvas, k4aFrame, 'ir', { dataset: sharedDataset });
  assert.equal(rDemo.rendered, true);
  assert.equal(rDemo.hasNativeIr, true);
  assert.ok(mock.getLastImageData());

  // Live CPV3 (no ir16) -> IR channel renders Rec.709 luminance of rgb and reports hasNativeIr: false
  const mock2 = makeMockCanvas(4, 4);
  const cpv3 = parseFrame(buildCpv3({
    depthMm: [1500, 2500],
    rgb: [100, 100, 100, 200, 50, 0],
    grid: { width: 4, height: 4, indices: [0, 5] },
  }));
  const rIr = renderNormalizedFrameFeed(mock2.canvas, cpv3, 'ir');
  assert.equal(rIr.rendered, true);
  assert.equal(rIr.hasNativeIr, false);
  assert.equal(rIr.note, 'rgb-luminance');
  const img = mock2.getLastImageData();
  assert.equal(img.data[0], 100); // exact grey for R=G=B
  assert.equal(img.data[1], 100);
  assert.equal(img.data[2], 100);
  const expectedLum = Math.round(0.2126 * 200 + 0.7152 * 50 + 0.0722 * 0);
  assert.equal(img.data[5 * 4], expectedLum);

  // Reuses cached ImageData across calls at same resolution
  const rDepth = renderNormalizedFrameFeed(mock2.canvas, cpv3, 'depth');
  assert.equal(rDepth.rendered, true);
  assert.equal(mock2.getCreateCalls(), 1, 'should reuse cached ImageData');

  // CPV1 with grid & sensorOrigin
  const cpv1 = parseFrame(buildCpv1({
    positions: [1, 0, -2],
    rgb: [12, 34, 56],
    grid: { width: 4, height: 4, indices: [2] },
  }));
  const rRgb = renderNormalizedFrameFeed(mock2.canvas, cpv1, 'rgb', { sensorOrigin: [1, 0, 0] });
  assert.equal(rRgb.rendered, true);
  assert.equal(rRgb.hasNativeIr, false);
  assert.deepEqual(Array.from(mock2.getLastImageData().data.slice(8, 11)), [12, 34, 56]);

  // CPV1 without grid
  const cpv1NoGrid = parseFrame(buildCpv1({ positions: [0, 0, -1] }));
  const rNoGrid = renderNormalizedFrameFeed(mock2.canvas, cpv1NoGrid, 'depth');
  assert.equal(rNoGrid.rendered, false);
  assert.equal(rNoGrid.hasGrid, false);
  assert.equal(mock2.getFillCalls(), 1);
});

await test('parseCpr1 (zero-copy, truncated tail, mixed formats) and CprPlayer', () => {
  // Invalid headers throw
  assert.throws(() => parseCpr1(new ArrayBuffer(4)));
  assert.throws(() => parseCpr1(Buffer.from('NOPE0000')));
  assert.throws(() => parseCpr1(buildCpr1([], 2)));

  // Odd-sized payloads force unaligned offsets inside CPR1!
  const f0 = buildCpv1({ sensorId: 0, frameId: 0, positions: [0, 0, -1], rgb: [1, 2, 3] }); // 35 B (odd)
  const f1 = buildCpv2({ sensorId: 1, frameId: 0, offset: [0, 0, -2], scale: 0.001, qpos: [0, 0, 0, 10, 20, 30], rgb: [9, 8, 7, 6, 5, 4] });
  const f2 = buildCpv3({ sensorId: 0, frameId: 1, depthMm: [1500, 1600, 1700], rgb: [1, 2, 3, 4, 5, 6, 7, 8, 9], grid: { width: 4, height: 4, indices: [0, 5, 10] } });
  const f3 = buildCpv3({ sensorId: 1, frameId: 1, depthMm: [2000], grid: { width: 4, height: 4, indices: [3] } });
  const f4 = buildCpv3({ sensorId: 0, frameId: 2, depthMm: [1800], grid: { width: 4, height: 4, indices: [1] } });

  const cprBuf = buildCpr1([
    { t: 0.0, payload: f0 },
    { t: 0.0, payload: f1 },
    { t: 0.1, payload: f2 },
    { t: 0.15, payload: f3 },
    { t: 0.2, payload: f4 },
  ]);

  const idx = parseCpr1(cprBuf);
  assert.equal(idx.version, 1);
  assert.equal(idx.buffer, cprBuf, 'zero-copy buffer reference');
  assert.equal(idx.frames.length, 5);
  assert.equal(idx.truncated, false);
  assertClose(idx.duration, 0.2, 1e-12);
  assert.deepEqual(idx.sensors, [0, 1]);
  assert.equal(idx.maxCount, 3);
  assert.deepEqual(idx.wireFormats, ['CPV1', 'CPV2', 'CPV3']);
  assert.equal(idx.frames[1].offset % 4, 3, 'confirm unaligned frame offset in CPR1');

  // Truncated mid-payload and mid-frame-header
  const truncPayload = parseCpr1(cprBuf.slice(0, cprBuf.byteLength - 5));
  assert.equal(truncPayload.frames.length, 4);
  assert.equal(truncPayload.truncated, true);
  assertClose(truncPayload.duration, 0.15, 1e-12);

  const truncHdr = parseCpr1(cprBuf.slice(0, idx.frames[4].offset - 4));
  assert.equal(truncHdr.frames.length, 4);
  assert.equal(truncHdr.truncated, true);

  // CprPlayer with sidecar calibrations (sensor 0 only) + fallback (sensor 1)
  let endedCount = 0;
  const player = new CprPlayer({ onEnded: () => { endedCount++; }, loop: false });
  const meta = {
    id: 'take-1',
    name: 'Test Take',
    calibrations: {
      '0': { depth: { w: 4, h: 4, fx: 4, fy: 4, cx: 2, cy: 2, dist: [0, 0, 0, 0, 0, 0, 0, 0] } },
    },
    rig_poses: {
      sensors: {
        '0': { R: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], t: [0.5, 0, 0] },
      },
    },
  };
  let st = player.load(cprBuf, meta);
  assert.equal(st.loaded, true);
  assert.equal(st.id, 'take-1');
  assert.equal(st.name, 'Test Take');
  assert.equal(st.missingCalib, true, 'sensor 1 CPV3 lacks calib');
  assert.equal(st.hasCalib, false);
  assert.deepEqual(player.getCalib(0).rig.t, [0.5, 0, 0], 'rig_poses attached to sidecar calib');

  const fb0 = normalizeSensorCalib({ sensor: 0, depth: { w: 8, h: 8, fx: 8, fy: 8, cx: 4, cy: 4, dist: [] } });
  const fb1 = normalizeSensorCalib({ sensor: 1, depth: { w: 4, h: 4, fx: 4, fy: 4, cx: 2, cy: 2, dist: [] } });
  const fb1Tbl = ensureCalibXyTable(fb1);
  player.setFallbackCalibs(new Map([[0, fb0], [1, fb1]]));
  assert.equal(player.getCalib(0).depth.w, 4, 'sidecar overrides fallback');
  assert.equal(player.getCalib(1).xyTable, fb1Tbl, 'fallback reuses xyTable');
  assert.equal(player.getAllCalibs().size, 2);
  st = player.getState();
  assert.equal(st.hasCalib, true);
  assert.equal(st.missingCalib, false);

  // Play, skip intermediate stale frame for sensor 0 (0.0 -> 0.12 emits s0:f1, s1:f0)
  const emitted = [];
  const collect = (frame, calib) => emitted.push({ sid: frame.sensorId, fid: frame.frameId, magic: frame.magic, frame, calib });
  assert.equal(player.play(), true);
  player.update(0.12, collect);
  assert.deepEqual(emitted.map((e) => `${e.sid}:${e.fid}:${e.magic}`), ['1:0:CPV2', '0:1:CPV3']);
  // Verify standalone CPV3 frame unprojects with its sidecar calib
  const u0 = ensureFrameXyz(emitted[1].frame, emitted[1].calib);
  assert.equal(u0.count, 3);

  // Pause & resume
  emitted.length = 0;
  player.pause();
  assert.equal(player.getState().paused, true);
  player.update(0.5, collect);
  assert.equal(emitted.length, 0);
  assertClose(player.getState().time, 0.12, 1e-9);

  // Speed 2x + non-looping end
  player.setSpeed(2.0);
  player.resume();
  player.update(0.05, collect); // 0.12 + 0.10 = 0.22 >= 0.20
  assert.deepEqual(emitted.map((e) => `${e.sid}:${e.fid}`), ['1:1', '0:2']);
  assert.equal(endedCount, 1);
  assert.equal(player.getState().playing, false);
  assertClose(player.getState().time, 0.2, 1e-9);

  // Coherent multi-sensor seek while stopped (emits on next update)
  emitted.length = 0;
  player.seek(0.12);
  player.update(0, collect);
  assert.deepEqual(emitted.map((e) => `${e.sid}:${e.fid}`), ['1:0', '0:1']);
  emitted.length = 0;
  player.update(0, collect);
  assert.equal(emitted.length, 0, 'pending seek snapshot emitted once');

  // Step backward/forward including equal-timestamp frames (0 and 1 both at t=0.0)
  player.step(-1, collect); // from idx 2 -> idx 1 (s1:0, s0:0)
  assert.equal(player.getState().frameIndex, 1);
  assert.deepEqual(emitted.map((e) => `${e.sid}:${e.fid}`), ['0:0', '1:0']);
  emitted.length = 0;
  player.step(-1, collect); // from idx 1 -> idx 0 (must NOT get stuck at 1!)
  assert.equal(player.getState().frameIndex, 0);
  assert.deepEqual(emitted.map((e) => `${e.sid}:${e.fid}`), ['0:0']);
  player.step(-10); // clamp to 0
  assert.equal(player.getState().frameIndex, 0);
  emitted.length = 0;
  player.step(10); // clamp to 4 (s0:2 at 0.2, s1:1 at 0.15)
  assert.equal(player.getState().frameIndex, 4);
  player.update(0, collect);
  assert.deepEqual(emitted.map((e) => `${e.sid}:${e.fid}`), ['1:1', '0:2']);

  // Loop wrap-around
  player.stop();
  player.setSpeed(1.0);
  player.setLoop(true);
  player.play();
  emitted.length = 0;
  player.update(0.2, collect); // exact boundary emits tail frames without overwriting with t=0
  assert.deepEqual(emitted.map((e) => `${e.sid}:${e.fid}`), ['1:1', '0:2']);
  assert.equal(player.getState().playing, true);
  emitted.length = 0;
  player.update(0.05, collect); // wrapped to 0 -> 0.05 emits t=0 frames
  assert.deepEqual(emitted.map((e) => `${e.sid}:${e.fid}`), ['0:0', '1:0']);
  emitted.length = 0;
  player.update(0.26, collect); // 0.05 + 0.26 = 0.31 -> wraps to 0.11 (s0:1, s1:0)
  assert.deepEqual(emitted.map((e) => `${e.sid}:${e.fid}`), ['1:0', '0:1']);
  assertClose(player.getState().time, 0.11, 1e-9);

  // CPV1-only take without calibrations is NOT missingCalib
  const cpv1Only = buildCpr1([{ t: 0, payload: f0 }]);
  const st1 = player.load(cpv1Only);
  assert.equal(st1.hasCalib, false);
  assert.equal(st1.missingCalib, false);
});

await test('RelayClient URL helpers (defaultWsUrl, wsUrlToHttpBase)', () => {
  assert.equal(defaultWsUrl({ protocol: 'http:', host: '192.168.1.50:8080', search: '' }), 'ws://192.168.1.50:8080');
  assert.equal(defaultWsUrl({ protocol: 'https:', host: 'quest.local:8443', search: '' }), 'wss://quest.local:8443');
  assert.equal(defaultWsUrl({ protocol: 'https:', host: 'quest.local', search: '?ws=wss%3A%2F%2Frelay.local%3A9443%2F' }), 'wss://relay.local:9443/');
  assert.equal(defaultWsUrl({ protocol: 'file:', host: '', search: '' }), 'ws://localhost:8080');
  assert.equal(defaultWsUrl(null), 'ws://localhost:8080');

  assert.equal(wsUrlToHttpBase('ws://localhost:8080/'), 'http://localhost:8080');
  assert.equal(wsUrlToHttpBase('wss://relay.local:8443/sub/?token=1#frag'), 'https://relay.local:8443/sub');
  assert.equal(wsUrlToHttpBase('ws://10.0.0.2:8080?a=b'), 'http://10.0.0.2:8080');
  assert.equal(wsUrlToHttpBase(''), '');
});

await test('RelayClient WS lifecycle, JSON dispatch, mailbox, watchdog drop/clear, backoff, FPS silence, HTTP', async () => {
  const clock = makeFakeClock();
  const { MockWebSocket, instances } = createMockWebSocketClass();

  const states = [];
  const rawArrivals = [];
  const autoFrames = [];
  const events = [];
  const timeouts = [];
  const statsLog = [];

  const fetchCalls = [];
  const mockFetch = async (url) => {
    fetchCalls.push(url);
    if (url.endsWith('/api/health')) {
      return { ok: true, status: 200, json: async () => ({ ok: true, wire: 'cpv3', sensors: [0, 1], has_demo: true }) };
    }
    if (url.endsWith('/recordings')) {
      return { ok: true, status: 200, json: async () => ([{ id: 't1', name: 'One' }]) };
    }
    if (url.endsWith('/recordings/t1/meta')) {
      return { ok: true, status: 200, json: async () => ({ id: 't1', calibrations: {} }) };
    }
    if (url.endsWith('/recordings/t1')) {
      const chunks = [new Uint8Array([1, 2, 3]), new Uint8Array([4, 5])];
      let i = 0;
      return {
        ok: true,
        status: 200,
        headers: { get: (k) => (k.toLowerCase() === 'content-length' ? '5' : null) },
        body: {
          getReader: () => ({
            read: async () => (i < chunks.length ? { done: false, value: chunks[i++] } : { done: true, value: undefined }),
          }),
        },
      };
    }
    return { ok: false, status: 404 };
  };

  const client = new RelayClient({
    onStateChange: (s, info) => states.push({ s, info }),
    onRawFrame: (sid, buf, hdr) => rawArrivals.push({ sid, fid: hdr.frameId, len: buf.byteLength }),
    onFrame: (buf, f) => autoFrames.push(f.frameId),
    onSensorCalib: (m) => events.push(['sensor_calib', m]),
    onRigPoses: (m) => events.push(['rig_poses', m]),
    onCalibStatus: (m) => events.push(['calib_status', m]),
    onSkeleton: (m) => events.push(['skeleton', m]),
    onRecordStatus: (m) => events.push(['record_status', m]),
    onRecordings: (m) => events.push(['recordings', m]),
    onNodeStatus: (m) => events.push(['node_status', m]),
    onRelayState: (m) => events.push(['relay_state', m]),
    onXrPose: (m) => events.push(['xr_pose', m]),
    onCmdError: (m) => events.push(['cmd_error', m]),
    onWatchdogTimeout: (key, cmd) => timeouts.push({ key, cmd }),
    onStats: (st) => statsLog.push(st),
    WebSocketImpl: MockWebSocket,
    fetchImpl: mockFetch,
    now: clock.now,
    setTimeoutImpl: (fn, ms) => clock.setTimeout(fn, ms),
    clearTimeoutImpl: (id) => clock.clearTimeout(id),
    setIntervalImpl: (fn, ms) => clock.setInterval(fn, ms),
    clearIntervalImpl: (id) => clock.clearInterval(id),
  });

  // send while disconnected returns false
  assert.equal(client.clearBg(), false);

  client.connect('ws://relay.test:8080/?x=1');
  assert.equal(client.getState(), 'connecting');
  assert.equal(client.getUrl(), 'ws://relay.test:8080/?x=1');
  assert.equal(client.getHttpBase(), 'http://relay.test:8080');
  assert.equal(instances.length, 1);
  const ws1 = instances[0];
  assert.equal(ws1.binaryType, 'arraybuffer');

  ws1.emitOpen();
  assert.equal(client.getState(), 'connected');

  // All 10 downstream JSON message types + unknown + malformed JSON
  const msgs = [
    { type: 'relay_state', wire: 'cpv3', sensors: [0, 1], settings: { denoise: 2 } },
    { type: 'sensor_calib', sensor: 0, depth: { w: 4, h: 4, fx: 4, fy: 4, cx: 2, cy: 2, dist: [] } },
    { type: 'rig_poses', sensors: {} },
    { type: 'calib_status', state: 'collecting', tier: 'fine' },
    { type: 'skeleton', sensor: 'fused', n: 2, joints: {} },
    { type: 'record_status', state: 'idle' },
    { type: 'recordings', items: [] },
    { type: 'node_status', sensor: 0, event: 'connected' },
    { type: 'xr_pose', sid: 7, head: { p: [0, 1.6, 0] } },
    { type: 'cmd_error', cmd: 'bogus', error: 'unknown command' },
    { type: 'future_unknown_msg', foo: 123 },
  ];
  for (const m of msgs) ws1.emitText(m);
  ws1.emitText('{not valid json');
  assert.equal(events.length, 10);
  assert.equal(events[0][0], 'relay_state');
  assert.equal(events[9][0], 'cmd_error');

  // Mailbox: 3 frames for sensor 0, 2 for sensor 1, 1 garbage -> onRawFrame fires for 5, drain returns newest 2
  const mk = (sid, fid) => buildCpv1({ sensorId: sid, frameId: fid, positions: [fid, 0, -1] }).buffer;
  ws1.emitBinary(mk(0, 1));
  ws1.emitBinary(mk(0, 2));
  ws1.emitBinary(mk(1, 10));
  ws1.emitBinary(mk(0, 3));
  ws1.emitBinary(mk(1, 11));
  ws1.emitBinary(new ArrayBuffer(8)); // ignored
  assert.equal(rawArrivals.length, 5);
  assert.equal(autoFrames.length, 0, 'autoParse defaults to false');
  assert.equal(client.getPendingCount(), 2);

  const drained = client.drainLatestFrames();
  assert.equal(drained.length, 2);
  assert.deepEqual(drained.map((f) => `${f.sensorId}:${f.frameId}`).sort(), ['0:3', '1:11']);
  assert.equal(client.drainLatestFrames().length, 0);

  // Stats + silence drop to 0 after 1500ms + recovery 0 -> >0
  let st = client.getStats();
  assert.equal(st.droppedFrames, 3);
  assert.ok(st.sensors[0].fps > 0 && st.sensors[1].fps > 0);
  assert.ok(st.kbps > 0);

  clock.advance(1000); // 2 stats ticks at 500ms
  assert.equal(statsLog.length, 2);
  ws1.emitBinary(mk(1, 12)); // keep sensor 1 alive
  clock.advance(600); // sensor 0 silent for 1600ms >= 1500ms; sensor 1 silent for 600ms
  st = client.getStats();
  assert.equal(st.sensors[0].fps, 0, 'sensor 0 FPS must drop to 0 after 1.5s silence');
  assert.equal(st.sensors[0].kbps, 0);
  assert.ok(st.sensors[1].fps > 0, 'sensor 1 still streaming');

  ws1.emitBinary(mk(0, 4)); // sensor 0 recovers
  st = client.getStats();
  assert.ok(st.sensors[0].fps > 0, 'sensor 0 FPS recovers 0 -> >0');

  // Convenience command methods
  ws1.sent.length = 0;
  client.captureBg();
  client.clearBg();
  client.setBgMargin(60);
  client.setDenoise(2);
  client.setErode(1);
  client.setCamera({ depth_mode: 'NFOV_UNBINNED', align: 'color_to_depth', fps: 30 });
  client.setImu(true);
  client.setTexture(true, 85);
  client.setIr(true, 0.7);
  client.nodeAdmin(1, 'restart');
  client.nodeAdmin(null, 'reboot');
  client.calibrateRough(12);
  client.calibrateFine(30, 0.05, { target_captures: 8 });
  client.calibrateFloor(4);
  client.reloadRigCalib();
  client.clearRigCalib();
  client.recordStart('demo');
  client.recordStop();
  client.listRecordings();
  client.deleteRecording('t1');
  client.sendXrPose({ head: { p: [0, 1.5, 0] } });

  const sent = ws1.sent.map((s) => JSON.parse(s));
  assert.deepEqual(sent[0], { cmd: 'capture_bg', frames: 60 });
  assert.deepEqual(sent[1], { cmd: 'clear_bg' });
  assert.deepEqual(sent[2], { cmd: 'set_bg_margin', mm: 60 });
  assert.deepEqual(sent[3], { cmd: 'set_denoise', min_neighbors: 2 });
  assert.deepEqual(sent[4], { cmd: 'set_erode', px: 1 });
  assert.deepEqual(sent[5], { cmd: 'set_camera', depth_mode: 'NFOV_UNBINNED', align: 'color_to_depth', fps: 30 });
  assert.deepEqual(sent[6], { cmd: 'set_imu', enabled: true });
  assert.deepEqual(sent[7], { cmd: 'set_texture', enabled: true, quality: 85 });
  assert.deepEqual(sent[8], { cmd: 'set_ir', enabled: true, gamma: 0.7 });
  assert.deepEqual(sent[9], { cmd: 'node_admin', action: 'restart', sensor: 1 });
  assert.deepEqual(sent[10], { cmd: 'node_admin', action: 'reboot' });
  assert.deepEqual(sent[11], { cmd: 'calibrate_rough', seconds: 12 });
  assert.deepEqual(sent[12], { cmd: 'calibrate_fine', seconds: 30, ball_radius: 0.05, target_captures: 8 });
  assert.deepEqual(sent[13], { cmd: 'calibrate_floor', seconds: 4 });
  assert.deepEqual(sent[14], { cmd: 'reload_rig_calib' });
  assert.deepEqual(sent[15], { cmd: 'clear_rig_calib' });
  assert.deepEqual(sent[16], { cmd: 'record_start', name: 'demo' });
  assert.deepEqual(sent[17], { cmd: 'record_stop' });
  assert.deepEqual(sent[18], { cmd: 'list_recordings' });
  assert.deepEqual(sent[19], { cmd: 'delete_recording', id: 't1' });
  assert.deepEqual(sent[20], { cmd: 'xr_pose', head: { p: [0, 1.5, 0] } });

  // Auto-clear all armed watchdogs via matching downstream messages
  ws1.emitText({ type: 'calib_status', state: 'collecting' });
  ws1.emitText({ type: 'rig_poses', sensors: {} });
  ws1.emitText({ type: 'record_status', state: 'idle' });
  ws1.emitText({ type: 'recordings', items: [] });
  clock.advance(5000);
  assert.equal(timeouts.length, 0, 'all watchdogs should have auto-cleared');

  // cmd_error clears matching custom watchdogKey by cmd name
  client.send({ cmd: 'new_cmd' }, { watchdogKey: 'custom_k' });
  ws1.emitText({ type: 'cmd_error', cmd: 'new_cmd', error: 'unknown command' });
  clock.advance(5000);
  assert.equal(timeouts.length, 0);

  // Manual clearWatchdog
  client.send({ cmd: 'manual_cmd' }, { watchdogKey: 'mk' });
  assert.equal(client.clearWatchdog('mk'), true);
  clock.advance(5000);
  assert.equal(timeouts.length, 0);

  // Watchdog timeout fires at 4000ms
  client.recordStart('hang');
  clock.advance(3999);
  assert.equal(timeouts.length, 0);
  clock.advance(1);
  assert.equal(timeouts.length, 1);
  assert.equal(timeouts[0].key, 'record');
  assert.equal(timeouts[0].cmd.cmd, 'record_start');

  // Exponential backoff reconnect (500, 1000, 2000, 4000, 4000) + stale socket ignored
  const staleOnMessage = ws1.onmessage;
  const staleOnClose = ws1.onclose;
  ws1.emitClose(1006, 'lost');
  assert.equal(client.getState(), 'reconnecting');
  const delays = [];
  delays.push(states[states.length - 1].info.delayMs);
  for (const expectedDelay of [500, 1000, 2000, 4000]) {
    clock.advance(expectedDelay);
    const cur = instances[instances.length - 1];
    cur.emitClose(1006, 'still down');
    delays.push(states[states.length - 1].info.delayMs);
  }
  assert.deepEqual(delays, [500, 1000, 2000, 4000, 4000]);

  // Stale socket callbacks must be ignored
  const prevEvents = events.length;
  const prevInstances = instances.length;
  staleOnMessage({ data: JSON.stringify({ type: 'relay_state', wire: 'cpv1', sensors: [] }) });
  staleOnClose({ code: 1006 });
  assert.equal(events.length, prevEvents);

  // disconnect() cancels pending reconnect and stops stats timer
  client.disconnect();
  assert.equal(client.getState(), 'disconnected');
  assert.equal(clock.pendingCount(), 0, 'all timers cleared on disconnect');
  clock.advance(20000);
  assert.equal(instances.length, prevInstances, 'no reconnect after disconnect');

  // HTTP helpers
  const health = await client.fetchHealth();
  assert.equal(health.ok, true);
  const recs = await client.fetchRecordings();
  assert.equal(recs.length, 1);
  const rmeta = await client.fetchRecordingMeta('t1');
  assert.equal(rmeta.id, 't1');
  const progress = [];
  const recBuf = await client.fetchRecording('t1', (frac, loaded, total) => progress.push([frac, loaded, total]));
  assert.deepEqual(Array.from(new Uint8Array(recBuf)), [1, 2, 3, 4, 5]);
  assert.deepEqual(progress, [[0.6, 3, 5], [1, 5, 5]]);
  await assert.rejects(() => client.fetchRecording('missing'), /HTTP 404/);

  // autoParse: true invokes onFrame(rawBuffer, parsedFrame)
  const ap = [];
  const apClient = new RelayClient({
    autoParse: true,
    onFrame: (raw, parsed) => ap.push({ len: raw.byteLength, fid: parsed.frameId }),
    WebSocketImpl: MockWebSocket,
  });
  apClient.connect('ws://relay.test:8080');
  const apWs = instances[instances.length - 1];
  apWs.emitOpen();
  apWs.emitBinary(mk(0, 99));
  assert.equal(ap.length, 1);
  assert.equal(ap[0].fid, 99);
  apClient.disconnect();
});

await test('exportPointsToPly (ASCII + binary LE, with/without RGB, skips NaN/Inf)', async () => {
  const pos = new Float32Array([
    1.0, 2.0, -3.5,
    NaN, 0.0, 0.0,
    -0.5, 1.25, 0.75,
    9.0, 9.0, 9.0, // excluded by count=3
  ]);
  const rgb = new Uint8Array([
    255, 128, 0,
    1, 2, 3,
    10, 20, 30,
    40, 50, 60,
  ]);

  // ASCII with RGB + newline-sanitized comment
  const asciiBlob = exportPointsToPly(pos, rgb, 3, { binary: false, comment: 'line1\nline2' });
  const ascii = await asciiBlob.text();
  const lines = ascii.trim().split('\n');
  assert.equal(lines[0], 'ply');
  assert.equal(lines[1], 'format ascii 1.0');
  assert.equal(lines[2], 'comment line1 line2');
  assert.equal(lines[3], 'element vertex 2');
  const endIdx = lines.indexOf('end_header');
  assert.equal(lines[endIdx + 1], '1.000000 2.000000 -3.500000 255 128 0');
  assert.equal(lines[endIdx + 2], '-0.500000 1.250000 0.750000 10 20 30');
  assert.equal(lines.length, endIdx + 3);

  // ASCII without RGB
  const asciiNoRgb = await exportPointsToPly(pos, null, 3).text();
  assert.ok(!asciiNoRgb.includes('property uchar red'));
  assert.ok(asciiNoRgb.endsWith('-0.500000 1.250000 0.750000\n'));

  // Binary LE with RGB (15 B/vertex)
  const binBlob = exportPointsToPly(pos, rgb, 3, { binary: true });
  const bin = Buffer.from(await binBlob.arrayBuffer());
  const marker = Buffer.from('end_header\n');
  const bodyOff = bin.indexOf(marker) + marker.length;
  assert.equal(bin.byteLength - bodyOff, 2 * 15);
  const dv = new DataView(bin.buffer, bin.byteOffset + bodyOff);
  assertClose(dv.getFloat32(0, true), 1.0, 1e-6);
  assertClose(dv.getFloat32(4, true), 2.0, 1e-6);
  assertClose(dv.getFloat32(8, true), -3.5, 1e-6);
  assert.equal(dv.getUint8(12), 255);
  assert.equal(dv.getUint8(13), 128);
  assert.equal(dv.getUint8(14), 0);
  assertClose(dv.getFloat32(15, true), -0.5, 1e-6);
  assert.equal(dv.getUint8(29), 30);

  // Binary LE without RGB (12 B/vertex) + empty count=0
  const binNoRgb = Buffer.from(await exportPointsToPly(pos, null, 3, { binary: true }).arrayBuffer());
  const off2 = binNoRgb.indexOf(marker) + marker.length;
  assert.equal(binNoRgb.byteLength - off2, 2 * 12);

  const emptyPly = await exportPointsToPly(new Float32Array(0), null, 0).text();
  assert.ok(emptyPly.includes('element vertex 0\n'));
  assert.ok(emptyPly.endsWith('end_header\n'));
});

await test('CpvScratchPool zero-alloc reuse, ring non-aliasing, unaligned offsets, and copy:true detachment', () => {
  const pool = new CpvScratchPool(4);
  const realCpr1 = fs.readFileSync(path.join(REPO_ROOT, 'recordings', 'take-20261218-112252.cpr'));
  const ab = realCpr1.buffer.slice(realCpr1.byteOffset, realCpr1.byteOffset + realCpr1.byteLength);
  const take = parseCpr1(ab);
  assert.ok(take.frames.length >= 12);

  // Pick 6 frames from the same sensor to wrap the 4-slot ring.
  const sid0 = take.frames[0].sensorId;
  const sameSensor = take.frames.filter((e) => e.sensorId === sid0 && e.count > 0).slice(0, 6);
  assert.equal(sameSensor.length, 6);

  // First 4 frames should use 4 distinct backing ArrayBuffers for decoded u/v/indices
  // (no aliasing among live frames; aligned depthMm stays zero-copy on `ab`).
  const first4 = sameSensor.slice(0, 4).map((e) => parseFrame(ab, e.offset, e.length, { pool }));
  const bufsU = new Set(first4.map((f) => f.u.buffer));
  const bufsIdx = new Set(first4.map((f) => f.indices.buffer));
  assert.equal(bufsU.size, 4, '4 consecutive frames for same sensor must use 4 distinct ring slots for u');
  assert.equal(bufsIdx.size, 4, '4 consecutive frames for same sensor must use 4 distinct ring slots for indices');

  // Verify exact value parity against unpooled parseFrame for each frame.
  for (let i = 0; i < 4; i++) {
    const ref = parseFrame(ab, sameSensor[i].offset, sameSensor[i].length, { copy: true });
    assert.deepEqual(Array.from(first4[i].depthMm), Array.from(ref.depthMm));
    assert.deepEqual(Array.from(first4[i].u), Array.from(ref.u));
    assert.deepEqual(Array.from(first4[i].v), Array.from(ref.v));
    assert.deepEqual(Array.from(first4[i].indices), Array.from(ref.indices));
  }

  // 5th frame reuses slot 0's backing buffer (when capacity suffices).
  const cap0 = first4[0].u.buffer.byteLength;
  const f4 = parseFrame(ab, sameSensor[4].offset, sameSensor[4].length, { pool });
  if (sameSensor[4].count * 2 <= cap0) {
    assert.equal(f4.u.buffer, first4[0].u.buffer, 'slot 0 backing buffer must be reused');
  }

  // copy: true bypasses the pool so caller owns an independent copy.
  const fCopy = parseFrame(ab, sameSensor[0].offset, sameSensor[0].length, { pool, copy: true });
  assert.ok(!bufsU.has(fCopy.u.buffer), 'copy: true must not alias pool buffers');

  // Unaligned offset (1 byte into container) uses pooled depthMm scratch and parses identically.
  const e0 = sameSensor[0];
  const unaligned = new Uint8Array(e0.length + 1);
  unaligned.set(new Uint8Array(ab, e0.offset, e0.length), 1);
  const fUnal = parseFrame(unaligned.buffer, 1, e0.length, { pool });
  const fRef = parseFrame(ab, e0.offset, e0.length, { copy: true });
  assert.notEqual(fUnal.depthMm.buffer, unaligned.buffer, 'unaligned depthMm must decode into scratch buffer');
  assert.deepEqual(Array.from(fUnal.depthMm), Array.from(fRef.depthMm));
});

await test('CprPlayer 16 ms multi-camera bundle lookahead commits skewed sibling sensors atomically', () => {
  assert.equal(DEFAULT_BUNDLE_WINDOW_SEC, 0.016);
  // Build a minimal CPR1 with 2 bundles of 3 sensors (skewed by 5 ms within each bundle, 33 ms between bundles).
  const mkCpv1 = (sid, fid) => {
    const buf = new ArrayBuffer(HEADER_BYTES + 12);
    const dv = new DataView(buf);
    dv.setUint8(0, 67); dv.setUint8(1, 80); dv.setUint8(2, 86); dv.setUint8(3, 49); // CPV1
    dv.setUint32(4, FLAG_POS, true);
    dv.setUint32(8, sid, true);
    dv.setUint32(12, fid, true);
    dv.setUint32(16, 1, true);
    dv.setFloat32(HEADER_BYTES, sid, true);
    dv.setFloat32(HEADER_BYTES + 4, 1.0, true);
    dv.setFloat32(HEADER_BYTES + 8, -2.0, true);
    return new Uint8Array(buf);
  };
  const entries = [
    [0.000, mkCpv1(0, 1)],
    [0.004, mkCpv1(1, 1)],
    [0.009, mkCpv1(2, 1)],
    [0.033, mkCpv1(0, 2)],
    [0.037, mkCpv1(1, 2)],
    [0.042, mkCpv1(2, 2)],
  ];
  let total = 8;
  for (const [, p] of entries) total += 12 + p.byteLength;
  const cpr = new Uint8Array(total);
  const dv = new DataView(cpr.buffer);
  cpr.set([67, 80, 82, 49], 0); // CPR1
  dv.setUint16(4, 1, true);
  dv.setUint16(6, 0, true);
  let off = 8;
  for (const [t, p] of entries) {
    dv.setFloat64(off, t, true);
    dv.setUint32(off + 8, p.byteLength, true);
    cpr.set(p, off + 12);
    off += 12 + p.byteLength;
  }

  // With default 16 ms bundle window, advancing to t=0.002 pulls all 3 sibling sensors atomically.
  const player = new CprPlayer({ loop: false });
  player.load(cpr.buffer);
  player.play({ fromStart: true });
  const batch1 = [];
  player.update(0.002, (f) => batch1.push([f.sensorId, f.frameId]));
  assert.deepEqual(batch1, [[0, 1], [1, 1], [2, 1]], 'bundle 1 must commit all 3 sensors atomically');

  // Next small tick at t=0.013 must NOT emit anything (bundle 2 is at t=0.033).
  const batchMid = [];
  player.update(0.011, (f) => batchMid.push([f.sensorId, f.frameId]));
  assert.deepEqual(batchMid, [], 'no duplicate or premature emissions between bundles');

  // Reaching t=0.034 commits all 3 sensors of bundle 2 atomically.
  const batch2 = [];
  player.update(0.021, (f) => batch2.push([f.sensorId, f.frameId]));
  assert.deepEqual(batch2, [[0, 2], [1, 2], [2, 2]], 'bundle 2 must commit all 3 sensors atomically');

  // With bundleWindowSec=0, t=0.002 only emits sensor 0 (old per-timestamp behavior).
  const playerNoWin = new CprPlayer({ loop: false, bundleWindowSec: 0 });
  playerNoWin.load(cpr.buffer);
  playerNoWin.play({ fromStart: true });
  const unbundled = [];
  playerNoWin.update(0.002, (f) => unbundled.push([f.sensorId, f.frameId]));
  assert.deepEqual(unbundled, [[0, 1]]);
});

await test('DecodeWorkerClient main-thread fallback in Node (LUT + K4AS + JPEG)', async () => {
  const dw = new DecodeWorkerClient();
  assert.equal(dw.isUsingWorker(), false, 'Node has no Web Worker; must use main-thread fallback');

  const calibJson = JSON.parse(fs.readFileSync(path.join(DATA_DIR, 'calibration.json'), 'utf8'));
  const cam0 = calibJson.cameras[0];
  const modeCal = cam0.modes[MODE_UNBINNED];
  const lutAsync = await dw.buildXyTableAsync(modeCal);
  const lutSync = buildXyTable(modeCal);
  assert.equal(lutAsync.width, lutSync.width);
  assert.equal(lutAsync.height, lutSync.height);
  assert.equal(lutAsync.validCount, lutSync.validCount);

  const sensorCal = k4aCameraToSensorCalib(cam0, MODE_UNBINNED);
  const lutDepth = await dw.buildXyTableFromDepthAsync(sensorCal.depth);
  assert.equal(lutDepth.width, sensorCal.depth.w);
  assert.equal(lutDepth.height, sensorCal.depth.h);

  const gz = fs.readFileSync(path.join(DATA_DIR, 'walk_nfov_unbinned.k4as.gz'));
  const k4asBuf = zlib.gunzipSync(gz);
  const ab = k4asBuf.buffer.slice(k4asBuf.byteOffset, k4asBuf.byteOffset + k4asBuf.byteLength);
  const decoded = await dw.decodeK4asAsync(ab, { compressed: false });
  assert.ok(decoded.nFrames > 0);
  assert.ok(decoded.nCams > 0);

  // Without createImageBitmap in Node, decodeJpegAsync rejects cleanly.
  await assert.rejects(
    () => dw.decodeJpegAsync(new Uint8Array([0xff, 0xd8, 0xff, 0xd9])),
    /createImageBitmap/,
  );
  dw.dispose();
});

await test('Phase 2: Bit-exact JS decompressRvl / compressRvl vs Python protocol/rvl.py', () => {
  const pyOut = execFileSync('python3', ['-c', `
import base64, json, numpy as np, sys
sys.path.insert(0, ${JSON.stringify(REPO_ROOT)})
from protocol import rvl
rng = np.random.default_rng(123)
cases = []
for name, arr in [
  ("all_zero", np.zeros((32, 48), dtype=np.uint16)),
  ("extremes", np.array([[0, 1, 65535, 0, 32768, 1, 0, 65535]], dtype=np.uint16)),
  ("blob", None),
]:
  if arr is None:
    yy, xx = np.mgrid[0:120, 0:160]
    arr = np.zeros((120, 160), dtype=np.uint16)
    m = ((xx - 80)**2 / 30**2 + (yy - 60)**2 / 40**2) < 1.0
    arr[m] = (1500 + (xx[m] - 80) * 3 + rng.integers(-12, 13, size=int(m.sum()))).astype(np.uint16)
  enc = rvl.compress(arr)
  cases.append({
    "name": name, "w": int(arr.shape[1]), "h": int(arr.shape[0]),
    "valid": int(np.count_nonzero(arr)),
    "enc_b64": base64.b64encode(enc).decode(),
    "raw_b64": base64.b64encode(arr.tobytes()).decode(),
  })
print(json.dumps(cases))
`], { encoding: 'utf8' });

  for (const tc of JSON.parse(pyOut)) {
    const enc = new Uint8Array(Buffer.from(tc.enc_b64, 'base64'));
    const rawBuf = Buffer.from(tc.raw_b64, 'base64');
    const raw = new Uint16Array(rawBuf.buffer, rawBuf.byteOffset, rawBuf.byteLength / 2);
    const numPx = tc.w * tc.h;

    const res = decompressRvlWithStats(enc, numPx, null, tc.w);
    assert.equal(res.ok, true, `${tc.name}: ok`);
    assert.equal(res.validCount, tc.valid, `${tc.name}: validCount`);
    assert.deepEqual(Array.from(res.depth), Array.from(raw), `${tc.name}: bit-exact decode`);

    // Unaligned byteOffset test
    const unal = new Uint8Array(enc.length + 3);
    unal.set(enc, 3);
    const outUnal = decompressRvl(unal.subarray(3), numPx);
    assert.deepEqual(Array.from(outUnal), Array.from(raw), `${tc.name}: unaligned decode`);

    // Round-trip encode matches Python byte-for-byte
    const reEnc = compressRvl(raw);
    assert.deepEqual(Array.from(reEnc), Array.from(enc), `${tc.name}: JS compressRvl matches Python`);
  }

  // Truncated / corrupt input returns ok=false without throwing.
  const bad = decompressRvlWithStats(new Uint8Array([0xff, 0xff, 0xff, 0xff]), 1000, null, 40);
  assert.equal(bad.ok, false);
});

await test('Phase 2: CPV4 byte-exact wire parity vs Python central/wire_preview.py + worker decode + feed', async () => {
  const pyOut = execFileSync('python3', ['-c', `
import base64, json, numpy as np, sys
sys.path.insert(0, ${JSON.stringify(REPO_ROOT)})
from protocol import rvl
from central.wire_preview import build_message_v4

w, h = 64, 48
depth = np.zeros((h, w), dtype=np.uint16)
depth[10:30, 12:44] = 1850
depth[15, 20] = 1920
rvl_bytes = rvl.compress(depth)
valid_cnt = int(np.count_nonzero(depth))
fake_jpeg = b"\\xff\\xd8\\xff\\xe0fakejpeg12345\\xff\\xd9"
fake_ctex = b"\\xff\\xd8\\xff\\xe0fakectex999\\xff\\xd9"
gravity = np.array([0.05, -0.98, -0.19], dtype=np.float32)

msg_jpeg = build_message_v4(
  sensor_id=2, frame_id=77, depth_bytes=rvl_bytes, grid_w=w, grid_h=h,
  count=valid_cnt, depth_rvl=True,
  color_bytes=fake_jpeg, color_jpeg=True, color_rect=(12, 10, 32, 20),
  gravity=gravity,
  texture={"width": 300, "height": 400, "crop": (100/1280, 80/720, 400/1280, 480/720), "data": fake_ctex},
  color_calib={"width": 1280, "height": 720},
)

raw_rgb = np.tile(np.array([10, 120, 240], dtype=np.uint8), (valid_cnt, 1)).tobytes()
msg_raw = build_message_v4(
  sensor_id=1, frame_id=78, depth_bytes=depth.tobytes(), grid_w=w, grid_h=h,
  count=0, depth_rvl=False,
  color_bytes=raw_rgb, color_jpeg=False,
)

print(json.dumps({
  "w": w, "h": h, "valid": valid_cnt,
  "raw_depth_b64": base64.b64encode(depth.tobytes()).decode(),
  "msg_jpeg_b64": base64.b64encode(msg_jpeg).decode(),
  "msg_raw_b64": base64.b64encode(msg_raw).decode(),
}))
`], { encoding: 'utf8' });

  const tc = JSON.parse(pyOut);
  const rawBuf = Buffer.from(tc.raw_depth_b64, 'base64');
  const expectedDepth = new Uint16Array(rawBuf.buffer, rawBuf.byteOffset, rawBuf.byteLength / 2);

  // 1. CPV4 with RVL + cropped JPEG + gravity + CTEX
  const bufJ = Buffer.from(tc.msg_jpeg_b64, 'base64');
  const abJ = bufJ.buffer.slice(bufJ.byteOffset, bufJ.byteOffset + bufJ.byteLength);
  const hdrJ = peekHeader(abJ);
  assert.equal(hdrJ.magic, 'CPV4');
  assert.equal(hdrJ.version, 4);
  assert.equal(hdrJ.sensorId, 2);
  assert.equal(hdrJ.frameId, 77);
  assert.equal(hdrJ.count, tc.valid);
  assert.equal(hdrJ.gridW, tc.w);
  assert.equal(hdrJ.gridH, tc.h);
  assert.ok((hdrJ.flags & (FLAG_V4_DEPTH_RVL | FLAG_V4_COLOR_JPEG | FLAG_V4_HAS_GRAVITY | FLAG_V4_HAS_TEXTURE)) !== 0);

  const fJ = parseFrame(abJ, 0, undefined, { strict: true });
  assert.equal(fJ.magic, 'CPV4');
  assert.equal(fJ.kind, 'depth');
  assert.equal(fJ.count, tc.valid);
  assert.deepEqual(Array.from(fJ.depthGrid), Array.from(expectedDepth));
  assert.deepEqual(fJ.colorCrop, [12, 10, 32, 20]);
  assert.deepEqual(fJ.activeRect, [12, 10, 32, 20]);
  assert.ok(fJ.colorJpeg && fJ.colorJpeg[0] === 0xff && fJ.colorJpeg[1] === 0xd8);
  assert.ok(fJ.texture && fJ.texture.data[0] === 0xff);
  assert.deepEqual(fJ.texture.rect, [100, 80, 300, 400]);
  assertClose(fJ.gravity[1], -0.98, 1e-5);

  // DecodeWorkerClient.decodeCpv4Async fallback in Node returns decoded depthGrid cleanly.
  const dw = new DecodeWorkerClient();
  const fW = await dw.decodeCpv4Async(abJ);
  assert.equal(fW.magic, 'CPV4');
  assert.deepEqual(Array.from(fW.depthGrid), Array.from(expectedDepth));
  dw.dispose();

  // 2. CPV4 with raw u16 depth + raw RGB + count=0 auto-counted
  const bufR = Buffer.from(tc.msg_raw_b64, 'base64');
  const abR = bufR.buffer.slice(bufR.byteOffset, bufR.byteOffset + bufR.byteLength);
  const fR = parseFrame(abR, 0, undefined, { strict: true });
  assert.equal(fR.magic, 'CPV4');
  assert.equal(fR.count, tc.valid, 'count=0 in CPV4 header must be auto-counted from depth');
  assert.deepEqual(Array.from(fR.depthGrid), Array.from(expectedDepth));
  assert.equal(fR.rgb.length, tc.valid * 3);
  assert.equal(fR.rgb[0], 10);
  assert.equal(fR.rgb[1], 120);
  assert.equal(fR.rgb[2], 240);

  // renderNormalizedFrameFeed handles dense CPV4 frames without crashing.
  const fakeCtx = {
    canvas: { width: 64, height: 48 },
    createImageData: (w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }),
    putImageData: () => {},
    fillRect: () => {},
  };
  const feedRes = renderNormalizedFrameFeed(fakeCtx, fR, 'depth');
  assert.equal(feedRes.rendered, true);
});

await test('Phase 2: RelayClient frameId-grouped drainCoherentFrames eliminates cross-shell tearing', () => {
  let now = 1000;
  const rc = new RelayClient({ now: () => now });
  const mkCpv4 = (sid, fid) => {
    const ab = new ArrayBuffer(CPV4_HEADER_BYTES + 16 + 4);
    const dv = new DataView(ab);
    dv.setUint32(0, 0x43505634, false); // CPV4
    dv.setUint16(4, 4, true); // version
    dv.setUint16(6, 0, true); // flags (raw u16)
    dv.setUint32(8, sid, true);
    dv.setUint32(12, fid, true);
    dv.setUint32(16, 1, true);
    dv.setUint16(20, 1, true); // gridW
    dv.setUint16(22, 1, true); // gridH
    dv.setUint8(24, 1);
    dv.setUint8(25, 1);
    dv.setUint32(28, 2, true); // depth_len = 2 bytes
    dv.setUint16(44, 1500, true);
    return ab;
  };

  // Establish 3 active sensors at frame 10.
  rc.enqueue(mkCpv4(0, 10));
  rc.enqueue(mkCpv4(1, 10));
  rc.enqueue(mkCpv4(2, 10));
  const b10 = rc.drainCoherentFrames();
  assert.equal(b10.length, 3);
  assert.deepEqual(b10.map((f) => [f.sensorId, f.frameId]), [[0, 10], [1, 10], [2, 10]]);

  // Frame 11 arrives partially (cam0, cam1), then cam0(12) arrives early BEFORE cam2(11)!
  now += 20;
  rc.enqueue(mkCpv4(0, 11));
  rc.enqueue(mkCpv4(1, 11));
  assert.deepEqual(rc.drainCoherentFrames(), [], 'must wait for cam2(11) rather than tearing');

  now += 5;
  rc.enqueue(mkCpv4(0, 12)); // early next frame from cam0
  assert.deepEqual(rc.drainCoherentFrames(), [], 'still waiting for complete bundle');

  now += 5;
  rc.enqueue(mkCpv4(2, 11)); // cam2(11) lands -> completes coherent bundle 11!
  const b11 = rc.drainCoherentFrames();
  assert.deepEqual(
    b11.map((f) => [f.sensorId, f.frameId]),
    [[0, 11], [1, 11], [2, 11]],
    'must emit exact frameId=11 bundle without mixing cam0(12)!'
  );

  // Now cam1(12) & cam2(12) land -> cam0(12) was preserved and completes bundle 12!
  now += 5;
  rc.enqueue(mkCpv4(1, 12));
  rc.enqueue(mkCpv4(2, 12));
  const b12 = rc.drainCoherentFrames();
  assert.deepEqual(b12.map((f) => [f.sensorId, f.frameId]), [[0, 12], [1, 12], [2, 12]]);

  // Newer complete bundle 14 preempts incomplete stale bundle 13!
  now += 10;
  rc.enqueue(mkCpv4(0, 13));
  rc.enqueue(mkCpv4(0, 14));
  rc.enqueue(mkCpv4(1, 14));
  rc.enqueue(mkCpv4(2, 14));
  const b14 = rc.drainCoherentFrames();
  assert.deepEqual(b14.map((f) => [f.sensorId, f.frameId]), [[0, 14], [1, 14], [2, 14]]);

  // Genuine sensor dropout falls back after maxWaitMs=60.
  now += 10;
  rc.enqueue(mkCpv4(0, 15));
  rc.enqueue(mkCpv4(1, 15));
  now += 40;
  assert.deepEqual(rc.drainCoherentFrames({ maxWaitMs: 60 }), []);
  now += 25;
  const fallback = rc.drainCoherentFrames({ maxWaitMs: 60 });
  assert.equal(fallback.length, 2, 'dropout fallback emits available sensors after 60 ms');
});

await test('Phase 2: CPR2 GOP container parity vs Python TakeRecorder + Range streaming + zlib + LRU + seek', async () => {
  const pyOut = execFileSync('python3', ['-c', `
import base64, json, os, tempfile, numpy as np, sys
sys.path.insert(0, ${JSON.stringify(REPO_ROOT)})
from protocol import rvl
from central.wire_preview import build_message_v4
from central.recording import TakeRecorder

with tempfile.TemporaryDirectory() as tmp:
  rec = TakeRecorder(tmp, fmt="CPR2", gop_ms=500)
  rec.start(name="phase2_cpr2_test", calibrations={"0": {"sensor": 0, "depth": {"w": 16, "h": 16, "fx": 20, "fy": 20, "cx": 8, "cy": 8}}})
  base_ns = 1_000_000_000_000
  # Write 4 GOPs (~2.0 s total, 20 frames across 2 sensors at 100 ms spacing)
  for i in range(20):
    t_ns = base_ns + i * 100_000_000
    for sid in (0, 1):
      d = np.zeros((16, 16), dtype=np.uint16)
      d[4:12, 4:12] = 1200 + i * 10 + sid
      payload = build_message_v4(
        sensor_id=sid, frame_id=i + 1, depth_bytes=rvl.compress(d), grid_w=16, grid_h=16,
        count=64, depth_rvl=True,
      )
      rec.add_frame(payload, timestamp_ns=t_ns + sid * 3_000_000)
  meta = rec.stop()
  cpr_path = os.path.join(tmp, f"{meta['id']}.cpr")
  with open(cpr_path, "rb") as f:
    raw = f.read()
  print(json.dumps({"meta": meta, "cpr_b64": base64.b64encode(raw).decode()}))
`], { encoding: 'utf8' });

  const { meta, cpr_b64 } = JSON.parse(pyOut);
  const fullBytes = new Uint8Array(Buffer.from(cpr_b64, 'base64'));
  const fullAb = fullBytes.buffer.slice(fullBytes.byteOffset, fullBytes.byteOffset + fullBytes.byteLength);

  // 1. Validate parseCpr2Meta (header + calib JSON + 2RPC footer + CRC32).
  const parsedMeta = parseCpr2Meta(fullAb);
  assert.equal(parsedMeta.format, 'CPR2');
  assert.equal(parsedMeta.version, 2);
  assert.ok(parsedMeta.seekIndex.length >= 3, `expected >=3 GOPs, got ${parsedMeta.seekIndex.length}`);
  assert.equal(parsedMeta.seekIndex.length, meta.seek_index.length);
  assert.ok(parsedMeta.calibrations && parsedMeta.calibrations['0']);

  // Corrupting a byte in seek index must fail CRC32 check.
  const corrupt = fullBytes.slice();
  corrupt[corrupt.length - 30] ^= 0xff;
  assert.throws(() => parseCpr2Meta(corrupt.buffer), /CRC32/);

  // 2. Streaming CprPlayer: fetches ONLY GOP 0 on loadStreaming, prefetches, evicts LRU, seeks via Range!
  const rangeCalls = [];
  const fetchRange = async (start, end) => {
    rangeCalls.push([start, end]);
    return fullAb.slice(start, end + 1);
  };
  const dw = new DecodeWorkerClient();
  const player = new CprPlayer({ loop: false });
  const st0 = await player.loadStreaming(meta, fetchRange, {
    decodeWorker: dw,
    maxCachedGops: 2,
    prefetchGops: 1,
  });
  assert.equal(st0.loaded, true);
  assert.equal(st0.format, 'CPR2');
  assert.equal(st0.streaming, true);
  assert.equal(st0.totalGops, meta.seek_index.length);
  // Wait briefly for background prefetch of GOP 1 to settle.
  await new Promise((r) => setTimeout(r, 30));
  assert.ok(rangeCalls.length <= 2, 'loadStreaming must NOT download the whole file (only GOP 0 + prefetch 1)');
  assert.ok(player.getState().cachedGops <= 2, 'LRU cache bounded by maxCachedGops=2');

  // Play GOP 0 frames via update().
  player.play({ fromStart: true });
  const played = [];
  player.update(0.05, (f) => played.push([f.sensorId, f.frameId, f.magic]));
  assert.equal(played.length, 2, 'opening bundle commits both sensors atomically');
  assert.equal(played[0][2], 'CPV4');

  // Seek directly to the LAST GOP -> binary search + Range fetch ONLY the target GOP!
  const lastGop = meta.seek_index[meta.seek_index.length - 1];
  const callsBeforeSeek = rangeCalls.length;
  const seeked = [];
  player.seek(lastGop.t + 0.05, (f) => seeked.push([f.sensorId, f.frameId]));
  await new Promise((r) => setTimeout(r, 50));
  assert.equal(rangeCalls.length, callsBeforeSeek + 1, 'seek must Range-fetch ONLY the target GOP');
  assert.equal(seeked.length, 2, 'seek emits both sensors from target GOP');
  assert.ok(seeked[0][1] > 10, 'seeked frameId is in final GOP');
  assert.ok(player.getState().cachedGops <= 2, 'LRU evicted oldest GOP to stay <= maxCachedGops');

  // Also test RelayClient.fetchRecordingRange HTTP Range header & 206 handling.
  let seenRangeHdr = null;
  const rc = new RelayClient({
    httpBase: 'http://relay.test:8080',
    fetchImpl: async (_url, opts) => {
      seenRangeHdr = opts && opts.headers && opts.headers.Range;
      return { ok: true, status: 206, arrayBuffer: async () => fullAb.slice(10, 30) };
    },
  });
  const sliced = await rc.fetchRecordingRange('t2', 10, 29);
  assert.equal(seenRangeHdr, 'bytes=10-29');
  assert.equal(sliced.byteLength, 20);

  dw.dispose();
  player.dispose();
});

await test('Vertical feed rotation mapping, sampleFrameRawViewPoint, and RelayClient rotation/floor-seed commands', () => {
  // normalizeSensorCalib preserves rotation & rotationMode across updates.
  const c1 = normalizeSensorCalib({
    sensor: 1,
    rotation: 270,
    rotation_mode: 'auto',
    depth: { w: 16, h: 12, fx: 16, fy: 16, cx: 8, cy: 6, dist: [] },
  });
  assert.equal(c1.rotation, 270);
  assert.equal(c1.rotationMode, 'auto');
  const c2 = normalizeSensorCalib({ ...c1, rig: null }, c1);
  assert.equal(c2.rotation, 270);
  assert.equal(c2.rotationMode, 'auto');
  const c3 = normalizeSensorCalib({
    sensor: 1,
    rotation: 90,
    rotation_mode: 90,
    depth: { w: 16, h: 12, fx: 16, fy: 16, cx: 8, cy: 6, dist: [] },
  }, c2);
  assert.equal(c3.rotation, 90);
  assert.equal(c3.rotationMode, 90);

  // feedGridToCanvasPoint <-> feedCanvasPointToGrid round-trip for 0/90/180/270 with letterboxing.
  for (const rotCw of [0, 90, 180, 270]) {
    const vp = { dx: 12, dy: 8, dw: 200, dh: 160, cw: 224, ch: 176, rotCw, gridW: 640, gridH: 576 };
    const pt = feedGridToCanvasPoint(0.25, 0.75, vp);
    const back = feedCanvasPointToGrid(pt.x, pt.y, vp);
    assert.ok(back, `expected inside for rot=${rotCw}`);
    assert.ok(Math.abs(back.nu - 0.25) < 1e-9, `nu mismatch for rot=${rotCw}`);
    assert.ok(Math.abs(back.nv - 0.75) < 1e-9, `nv mismatch for rot=${rotCw}`);
    assert.equal(feedCanvasPointToGrid(4, 50, vp), null);
    assert.equal(feedCanvasPointToGrid(50, 172, vp), null);
  }
  // For rotCw=90, feet on the right of raw image (nu=1, nv=0.5) appear at bottom center (rx=0.5, ry=1).
  const vp90 = { dx: 0, dy: 0, dw: 288, dh: 320, cw: 288, ch: 320, rotCw: 90, gridW: 320, gridH: 288 };
  const feet = feedGridToCanvasPoint(1, 0.5, vp90);
  assert.ok(Math.abs(feet.x - 144) < 1e-9 && Math.abs(feet.y - 320) < 1e-9);

  // sampleFrameRawViewPoint: dense CPV4 (with a single outlier pixel ignored by median).
  const calib = normalizeSensorCalib({
    sensor: 0,
    depth: { w: 16, h: 12, fx: 16, fy: 16, cx: 8, cy: 6, dist: [] },
  });
  ensureCalibXyTable(calib);
  const depthGrid = new Uint16Array(16 * 12);
  depthGrid.fill(2000);
  depthGrid[6 * 16 + 8] = 500; // single flying-pixel spike at click center
  const denseFrame = { kind: 'depth', gridW: 16, gridH: 12, stepU: 1, stepV: 1, count: 192, depthGrid };
  const pDense = sampleFrameRawViewPoint(denseFrame, calib, 8.5 / 16, 6.5 / 12);
  assert.ok(pDense && Math.abs(pDense[2] + 2.0) < 1e-3, `expected z=-2.0, got ${pDense}`);

  // Sparse CPV3 depth frame with empty hole returns null when outside radius.
  const sparseFrame = {
    kind: 'depth', gridW: 16, gridH: 12, stepU: 1, stepV: 1, count: 1,
    u: new Uint16Array([12]), v: new Uint16Array([6]), depthMm: new Uint16Array([2000]),
  };
  const pSparse = sampleFrameRawViewPoint(sparseFrame, calib, 12.5 / 16, 6.5 / 12, { radiusPx: 2 });
  assert.ok(pSparse);
  assert.ok(Math.abs(pSparse[0] - 0.5) < 1e-3 && Math.abs(pSparse[1]) < 1e-3 && Math.abs(pSparse[2] + 2.0) < 1e-3);
  assert.equal(sampleFrameRawViewPoint(sparseFrame, calib, 0.05, 0.05, { radiusPx: 2 }), null);

  // XYZ frame inverse-transforms by displayRig (R_z(-90) + translation).
  const displayRig = { R: [0, 1, 0, -1, 0, 0, 0, 0, 1], t: [1.0, 2.0, -0.5] };
  // Raw point (0.4, -0.3, -2.0) -> R*p + t = (-0.3 + 1.0, -0.4 + 2.0, -2.5) = (0.7, 1.6, -2.5).
  const xyzFrame = {
    kind: 'xyz',
    count: 1,
    positions: new Float32Array([0.7, 1.6, -2.5]),
    grid: { width: 10, height: 10, indices: new Uint32Array([5 * 10 + 5]) },
  };
  const pXyz = sampleFrameRawViewPoint(xyzFrame, null, 0.55, 0.55, { displayRig, radiusPx: 2 });
  assert.ok(pXyz);
  assert.ok(Math.abs(pXyz[0] - 0.4) < 1e-5 && Math.abs(pXyz[1] + 0.3) < 1e-5 && Math.abs(pXyz[2] + 2.0) < 1e-5);

  // RelayClient.setRotation, refreshImu, and calibrateFloor with seeds.
  const sent = [];
  class StubWs {
    static OPEN = 1;
    constructor() { this.readyState = 1; }
    send(s) { sent.push(JSON.parse(s)); }
    close() {}
  }
  const rc = new RelayClient({ WebSocketImpl: StubWs, setTimeoutImpl: () => 1, clearTimeoutImpl: () => {} });
  rc.connect('ws://localhost:8799');
  rc.setRotation(2, 270);
  rc.setRotation(2, 'auto');
  rc.refreshImu();
  rc.calibrateFloor(1.5, { seeds: { '0': [0.1, -1.0, -2.0] } });
  rc.calibrateFloor(3);
  assert.deepEqual(sent, [
    { cmd: 'set_rotation', sensor: 2, rotation: 270 },
    { cmd: 'set_rotation', sensor: 2, rotation: 'auto' },
    { cmd: 'set_imu', once: true },
    { cmd: 'calibrate_floor', seconds: 1.5, seeds: { '0': [0.1, -1.0, -2.0] } },
    { cmd: 'calibrate_floor', seconds: 3 },
  ]);
  rc.disconnect();
});

await test('No Unicode em-dashes in web/js/protocol/*.js', () => {
  const dir = path.join(REPO_ROOT, 'web', 'js', 'protocol');
  for (const file of ['k4a_data.js', 'cpv.js', 'cpr.js', 'relay_client.js', 'decode_worker.js', 'rvl.js']) {
    const text = fs.readFileSync(path.join(dir, file), 'utf8');
    assert.ok(!text.includes('\u2014'), `Found em-dash in ${file}`);
  }
});

console.log(`\nAll ${passed} protocol test suites passed.`);
