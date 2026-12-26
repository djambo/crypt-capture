// Zero-dependency CPV1 / CPV2 / CPV3 binary preview-frame parser and CPU
// unprojection helpers (see docs/preview_protocol.md).
//
// Shared 20-byte little-endian header:
//   magic    4s   "CPV1" | "CPV2" | "CPV3"
//   flags    u32  bit0=pos, bit1=rgb, bit2=gravity, bit3=grid, bit4=uv, bit5=texture
//   sensorId u32
//   frameId  u32
//   count    u32  number of valid points (0 is valid, e.g. empty room after bg sub)
//
// Error handling: `peekHeader` and `parseFrame` return `null` on unknown magic,
// out-of-range slices, truncated blocks, or malformed metadata. Pass
// `{ strict: true }` to `parseFrame` to throw a descriptive `Error` instead.
//
// Alignment: arbitrary `byteOffset` (such as zero-copy CPR1 slices) and
// unaligned payload offsets (e.g. after `count * 3` RGB bytes) are handled
// safely; aligned little-endian slices return zero-copy typed-array views
// unless `opts.copy` is true, and unaligned/big-endian slices are copied into
// fresh aligned typed arrays.

import { composeGridToWorld, flattenR9 } from '../engine/math3d.js';
import { ensureCalibXyTable } from './k4a_data.js';
import { decompressRvlWithStats } from './rvl.js';

export const HEADER_BYTES = 20;
export const TEXTURE_HEADER_BYTES = 25; // u8 fmt + u16 w + u16 h + u32 len + 4*f32 crop
export const CPV4_HEADER_BYTES = 28;
export const CPV4_DESC_BYTES = 16; // <IIHHHH> depth_len, color_len, x0, y0, bw, bh
export const CPV4_TEX_HEADER_BYTES = 12; // <HHHHI> tex_x0, tex_y0, tex_w, tex_h, tex_len

export const CPV1_MAGIC = 0x43505631; // "CPV1" big-endian u32
export const CPV2_MAGIC = 0x43505632; // "CPV2" big-endian u32
export const CPV3_MAGIC = 0x43505633; // "CPV3" big-endian u32
export const CPV4_MAGIC = 0x43505634; // "CPV4" big-endian u32

export const FLAG_POS = 0x01;
export const FLAG_RGB = 0x02;
export const FLAG_GRAVITY = 0x04;
export const FLAG_GRID = 0x08;
export const FLAG_UV = 0x10;
export const FLAG_TEXTURE = 0x20;

// CPV4 flag bitmask (locked Phase 2 contract #26).
export const FLAG_V4_HAS_RGB = 0x01;
export const FLAG_V4_HAS_GRAVITY = 0x02;
export const FLAG_V4_COLOR_JPEG = 0x04;
export const FLAG_V4_HAS_TEXTURE = 0x08;
export const FLAG_V4_IR_GRAY = 0x10;
export const FLAG_V4_DEPTH_RVL = 0x20;
export const FLAG_V4_TEXTURE_SYNCED = 0x40;

function pad4(n) {
  return (4 - (n & 3)) & 3;
}

const IS_LITTLE_ENDIAN = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;
const CPV2_QUANT_BYTES = 16;
const CPV3_STEP_BYTES = 4;

let _frameSeq = 0;

/**
 * Per-sensor ring pool of reusable scratch TypedArrays for `parseFrame`.
 * Eliminates ~19 MB/s per-frame GC churn from CPV3 bitmap unpacking and
 * unaligned TypedArray copies while keeping recent frames alias-free.
 */
export class CpvScratchPool {
  constructor(slotsPerSensor = 4) {
    this._slots = Math.max(2, slotsPerSensor | 0);
    this._bySensor = new Map();
  }

  acquire(sensorId) {
    let rec = this._bySensor.get(sensorId);
    if (!rec) {
      rec = { ring: new Array(this._slots), cursor: 0 };
      for (let i = 0; i < this._slots; i++) rec.ring[i] = {};
      this._bySensor.set(sensorId, rec);
    }
    const slot = rec.ring[rec.cursor];
    rec.cursor = (rec.cursor + 1) % this._slots;
    return slot;
  }

  clear() {
    this._bySensor.clear();
  }
}

function borrowTyped(scratch, key, Ctor, count) {
  if (!scratch) return new Ctor(count);
  let buf = scratch[key];
  if (!buf || !(buf instanceof Ctor) || buf.length < count) {
    const cap = Math.max(count, buf ? Math.ceil(buf.length * 1.35) : 0);
    buf = new Ctor(cap);
    scratch[key] = buf;
  }
  return buf.length === count ? buf : buf.subarray(0, count);
}

function resolveSlice(buffer, byteOffset = 0, byteLength = undefined) {
  let buf;
  let viewStart;
  let viewLen;
  if (buffer instanceof ArrayBuffer) {
    buf = buffer;
    viewStart = 0;
    viewLen = buffer.byteLength;
  } else if (typeof SharedArrayBuffer !== 'undefined' && buffer instanceof SharedArrayBuffer) {
    buf = buffer;
    viewStart = 0;
    viewLen = buffer.byteLength;
  } else if (ArrayBuffer.isView(buffer)) {
    buf = buffer.buffer;
    viewStart = buffer.byteOffset;
    viewLen = buffer.byteLength;
  } else {
    return null;
  }

  if (!Number.isInteger(byteOffset) || byteOffset < 0 || byteOffset > viewLen) {
    return null;
  }
  const len =
    byteLength === undefined || byteLength === null ? viewLen - byteOffset : byteLength;
  if (!Number.isInteger(len) || len < 0 || byteOffset + len > viewLen) {
    return null;
  }
  return { buf, base: viewStart + byteOffset, len };
}

function magicToString(magicU32) {
  if (magicU32 === CPV1_MAGIC) return 'CPV1';
  if (magicU32 === CPV2_MAGIC) return 'CPV2';
  if (magicU32 === CPV3_MAGIC) return 'CPV3';
  if (magicU32 === CPV4_MAGIC) return 'CPV4';
  return null;
}

function readU8(buf, absOff, count, copy) {
  if (count === 0) return new Uint8Array(0);
  if (!copy) return new Uint8Array(buf, absOff, count);
  const out = new Uint8Array(count);
  out.set(new Uint8Array(buf, absOff, count));
  return out;
}

function readU16(buf, absOff, count, copy, scratch = null, key = null) {
  if (count === 0) return new Uint16Array(0);
  if (IS_LITTLE_ENDIAN && !copy && (absOff & 1) === 0) {
    return new Uint16Array(buf, absOff, count);
  }
  const out = (!copy && scratch && key) ? borrowTyped(scratch, key, Uint16Array, count) : new Uint16Array(count);
  if (IS_LITTLE_ENDIAN) {
    new Uint8Array(out.buffer, out.byteOffset, count * 2).set(new Uint8Array(buf, absOff, count * 2));
    return out;
  }
  const dv = new DataView(buf, absOff, count * 2);
  for (let i = 0; i < count; i++) {
    out[i] = dv.getUint16(i * 2, true);
  }
  return out;
}

function readU32(buf, absOff, count, copy, scratch = null, key = null) {
  if (count === 0) return new Uint32Array(0);
  if (IS_LITTLE_ENDIAN && !copy && (absOff & 3) === 0) {
    return new Uint32Array(buf, absOff, count);
  }
  const out = (!copy && scratch && key) ? borrowTyped(scratch, key, Uint32Array, count) : new Uint32Array(count);
  if (IS_LITTLE_ENDIAN) {
    new Uint8Array(out.buffer, out.byteOffset, count * 4).set(new Uint8Array(buf, absOff, count * 4));
    return out;
  }
  const dv = new DataView(buf, absOff, count * 4);
  for (let i = 0; i < count; i++) {
    out[i] = dv.getUint32(i * 4, true);
  }
  return out;
}

function readF32(buf, absOff, count, copy, scratch = null, key = null) {
  if (count === 0) return new Float32Array(0);
  if (IS_LITTLE_ENDIAN && !copy && (absOff & 3) === 0) {
    return new Float32Array(buf, absOff, count);
  }
  const out = (!copy && scratch && key) ? borrowTyped(scratch, key, Float32Array, count) : new Float32Array(count);
  if (IS_LITTLE_ENDIAN) {
    new Uint8Array(out.buffer, out.byteOffset, count * 4).set(new Uint8Array(buf, absOff, count * 4));
    return out;
  }
  const dv = new DataView(buf, absOff, count * 4);
  for (let i = 0; i < count; i++) {
    out[i] = dv.getFloat32(i * 4, true);
  }
  return out;
}

function decodeBitmapIndices(buf, absOff, bitmapLen, totalCells, count, scratch = null) {
  const indices = count === 0 ? new Uint32Array(0) : borrowTyped(scratch, 'indices', Uint32Array, count);
  if (count === 0) return indices;
  const bits = new Uint8Array(buf, absOff, bitmapLen);
  const lastByte = bitmapLen - 1;
  const rem = totalCells & 7;
  const lastMask = rem === 0 ? 0xff : (1 << rem) - 1;
  let k = 0;

  for (let b = 0; b < bitmapLen; b++) {
    let byte = bits[b];
    if (b === lastByte) byte &= lastMask;
    if (byte === 0) continue;
    const base = b * 8;
    while (byte !== 0) {
      if (k >= count) return null; // more set bits than header count
      const lsb = byte & -byte;
      indices[k++] = base + (31 - Math.clz32(lsb));
      byte ^= lsb;
    }
  }
  return k === count ? indices : null;
}

function decodeBitmapIndicesAndUv(buf, absOff, bitmapLen, gridW, gridH, count, scratch = null) {
  if (count === 0) {
    return { indices: new Uint32Array(0), u: new Uint16Array(0), v: new Uint16Array(0) };
  }
  const indices = borrowTyped(scratch, 'indices', Uint32Array, count);
  const u = borrowTyped(scratch, 'u', Uint16Array, count);
  const v = borrowTyped(scratch, 'v', Uint16Array, count);

  const totalCells = gridW * gridH;
  const bits = new Uint8Array(buf, absOff, bitmapLen);
  const lastByte = bitmapLen - 1;
  const rem = totalCells & 7;
  const lastMask = rem === 0 ? 0xff : (1 << rem) - 1;

  let k = 0;
  let row = 0;
  let rowStart = 0;
  let rowEnd = gridW;

  for (let b = 0; b < bitmapLen; b++) {
    let byte = bits[b];
    if (b === lastByte) byte &= lastMask;
    if (byte === 0) continue;
    const base = b * 8;
    while (byte !== 0) {
      if (k >= count) return null; // more set bits than header count
      const lsb = byte & -byte;
      const idx = base + (31 - Math.clz32(lsb));
      if (idx >= rowEnd) {
        if (idx < rowEnd + gridW) {
          row++;
          rowStart = rowEnd;
          rowEnd += gridW;
        } else {
          row = Math.floor(idx / gridW);
          rowStart = row * gridW;
          rowEnd = rowStart + gridW;
        }
      }
      indices[k] = idx;
      u[k] = idx - rowStart;
      v[k] = row;
      k++;
      byte ^= lsb;
    }
  }
  return k === count ? { indices, u, v } : null;
}

function parseUvAndTexture(dv, buf, base, len, off, flags, count, copy, keepUv, fail, scratch = null) {
  let uv = null;
  if (flags & FLAG_UV) {
    const uvBytes = count * 4;
    if (off + uvBytes > len) {
      return fail(`Truncated UV block (need ${uvBytes} bytes at offset ${off}, have ${len - off})`);
    }
    if (keepUv) {
      uv = readU16(buf, base + off, count * 2, copy, scratch, 'uv');
    }
    off += uvBytes;
  }

  let texture = null;
  if (flags & FLAG_TEXTURE) {
    if (off + TEXTURE_HEADER_BYTES > len) {
      return fail(`Truncated texture header at offset ${off}`);
    }
    const format = dv.getUint8(off);
    const width = dv.getUint16(off + 1, true);
    const height = dv.getUint16(off + 3, true);
    const texLen = dv.getUint32(off + 5, true);
    const crop = [
      dv.getFloat32(off + 9, true),
      dv.getFloat32(off + 13, true),
      dv.getFloat32(off + 17, true),
      dv.getFloat32(off + 21, true),
    ];
    off += TEXTURE_HEADER_BYTES;
    if (off + texLen > len) {
      return fail(`Truncated texture payload (need ${texLen} bytes at offset ${off}, have ${len - off})`);
    }
    texture = {
      format,
      width,
      height,
      crop,
      data: readU8(buf, base + off, texLen, copy),
    };
    off += texLen;
  }

  return { uv, texture, off };
}

/**
 * Cheaply inspect the 20-byte CPV1/CPV2/CPV3 or 28-byte CPV4 header without
 * parsing payloads. Returns `{ magic, flags, sensorId, frameId, count, ... }`
 * or `null` if invalid.
 */
export function peekHeader(buffer, byteOffset = 0, byteLength = undefined) {
  const slice = resolveSlice(buffer, byteOffset, byteLength);
  if (!slice || slice.len < HEADER_BYTES) return null;
  const dv = new DataView(slice.buf, slice.base, Math.min(slice.len, CPV4_HEADER_BYTES));
  const magic = magicToString(dv.getUint32(0, false));
  if (!magic) return null;
  if (magic === 'CPV4') {
    if (slice.len < CPV4_HEADER_BYTES) return null;
    const version = dv.getUint16(4, true);
    if (version !== 4) return null;
    return {
      magic: 'CPV4',
      version,
      flags: dv.getUint16(6, true),
      sensorId: dv.getUint32(8, true),
      frameId: dv.getUint32(12, true),
      count: dv.getUint32(16, true),
      gridW: dv.getUint16(20, true),
      gridH: dv.getUint16(22, true),
      stepU: dv.getUint8(24) || 1,
      stepV: dv.getUint8(25) || 1,
    };
  }
  return {
    magic,
    flags: dv.getUint32(4, true),
    sensorId: dv.getUint32(8, true),
    frameId: dv.getUint32(12, true),
    count: dv.getUint32(16, true),
  };
}

/**
 * Parse a single `CPV1`, `CPV2`, `CPV3`, or `CPV4` binary frame into a `NormalizedFrame`.
 *
 * Options:
 * - `copy` (boolean, default `false`): detach returned typed arrays from `buffer`.
 * - `strict` (boolean, default `false`): throw an `Error` instead of returning `null`.
 * - `frameKey` (string | number, optional): explicit `frameKey` override.
 * - `decodeDepth` (boolean, default `true`): for CPV4, decode RVL/raw depth into `depthGrid`.
 */
export function parseFrame(buffer, byteOffset = 0, byteLength = undefined, opts = {}) {
  const copy = Boolean(opts && opts.copy);
  const strict = Boolean(opts && opts.strict);
  const decodeDepth = !(opts && opts.decodeDepth === false);
  const fail = (reason) => {
    if (strict) throw new Error(reason);
    return null;
  };

  const slice = resolveSlice(buffer, byteOffset, byteLength);
  if (!slice) return fail('Invalid buffer or byteOffset/byteLength range');
  const { buf, base, len } = slice;
  if (len < HEADER_BYTES) {
    return fail(`CPV frame too short (${len} < ${HEADER_BYTES} bytes)`);
  }

  const dv = new DataView(buf, base, len);
  const magic = magicToString(dv.getUint32(0, false));
  if (!magic) return fail('Unknown CPV magic header');

  if (magic === 'CPV4') {
    if (len < CPV4_HEADER_BYTES) {
      return fail(`CPV4 frame too short (${len} < ${CPV4_HEADER_BYTES} bytes)`);
    }
    const version = dv.getUint16(4, true);
    if (version !== 4) return fail(`Unsupported CPV4 version: ${version}`);
    const flags = dv.getUint16(6, true);
    const sensorId = dv.getUint32(8, true);
    const frameId = dv.getUint32(12, true);
    let count = dv.getUint32(16, true);
    const gridW = dv.getUint16(20, true);
    const gridH = dv.getUint16(22, true);
    const stepU = dv.getUint8(24) || 1;
    const stepV = dv.getUint8(25) || 1;
    const frameKey =
      opts && opts.frameKey !== undefined && opts.frameKey !== null
        ? opts.frameKey
        : `CPV4:${sensorId}:${frameId}:${++_frameSeq}`;
    const scratch = !copy && opts
      ? (opts.scratch || (opts.pool && typeof opts.pool.acquire === 'function' ? opts.pool.acquire(sensorId) : null))
      : null;

    let off = CPV4_HEADER_BYTES;
    let gravity = null;
    if (flags & FLAG_V4_HAS_GRAVITY) {
      if (off + 12 > len) return fail('Truncated CPV4 gravity block');
      gravity = [
        dv.getFloat32(off, true),
        dv.getFloat32(off + 4, true),
        dv.getFloat32(off + 8, true),
      ];
      off += 12;
    }

    if (off + CPV4_DESC_BYTES > len) {
      return fail('Truncated CPV4 payload descriptors');
    }
    const depthLen = dv.getUint32(off, true);
    const colorLen = dv.getUint32(off + 4, true);
    const colorX0 = dv.getUint16(off + 8, true);
    const colorY0 = dv.getUint16(off + 10, true);
    const colorBw = dv.getUint16(off + 12, true);
    const colorBh = dv.getUint16(off + 14, true);
    off += CPV4_DESC_BYTES;

    const depthPadded = depthLen + pad4(depthLen);
    if (off + depthLen > len) {
      return fail(`Truncated CPV4 depth payload (need ${depthLen}, have ${len - off})`);
    }
    const depthBytes = readU8(buf, base + off, depthLen, copy);
    const depthAbsOff = base + off;
    off += Math.min(depthPadded, len - off);

    let colorBytes = null;
    if (colorLen > 0) {
      if (off + colorLen > len) {
        return fail(`Truncated CPV4 color payload (need ${colorLen}, have ${len - off})`);
      }
      colorBytes = readU8(buf, base + off, colorLen, copy);
      const colorPadded = colorLen + pad4(colorLen);
      off += Math.min(colorPadded, len - off);
    }

    let texture = null;
    if (flags & FLAG_V4_HAS_TEXTURE) {
      if (off + CPV4_TEX_HEADER_BYTES > len) {
        return fail('Truncated CPV4 CTEX header');
      }
      const texX0 = dv.getUint16(off, true);
      const texY0 = dv.getUint16(off + 2, true);
      const texW = dv.getUint16(off + 4, true);
      const texH = dv.getUint16(off + 6, true);
      const texLen = dv.getUint32(off + 8, true);
      off += CPV4_TEX_HEADER_BYTES;
      if (off + texLen > len) {
        return fail(`Truncated CPV4 CTEX payload (need ${texLen}, have ${len - off})`);
      }
      const texData = readU8(buf, base + off, texLen, copy);
      texture = {
        format: 1,
        width: texW,
        height: texH,
        rect: [texX0, texY0, texW, texH],
        crop: null,
        data: texData,
        synced: Boolean(flags & FLAG_V4_TEXTURE_SYNCED),
      };
    }

    const totalPixels = gridW * gridH;
    const isRvl = Boolean(flags & FLAG_V4_DEPTH_RVL);
    let depthGrid = null;
    let activeRect = [0, 0, gridW, gridH];

    if (decodeDepth && totalPixels > 0) {
      if (isRvl) {
        if (depthLen > 0) {
          const outU16 = borrowTyped(scratch, 'depthGrid', Uint16Array, totalPixels);
          const dec = decompressRvlWithStats(depthBytes, totalPixels, outU16, gridW);
          if (!dec.ok) return fail('Corrupt or truncated CPV4 RVL depth payload');
          depthGrid = dec.depth;
          if (count === 0) count = dec.validCount;
          activeRect = dec.maxX >= dec.minX
            ? [dec.minX, dec.minY, dec.maxX - dec.minX + 1, dec.maxY - dec.minY + 1]
            : [0, 0, 0, 0];
        } else {
          depthGrid = borrowTyped(scratch, 'depthGrid', Uint16Array, totalPixels);
          depthGrid.fill(0);
          count = 0;
          activeRect = [0, 0, 0, 0];
        }
      } else {
        if (depthLen < totalPixels * 2) {
          return fail(`Truncated CPV4 raw depth (need ${totalPixels * 2}, have ${depthLen})`);
        }
        depthGrid = readU16(buf, depthAbsOff, totalPixels, copy, scratch, 'depthGrid');
        let minX = gridW, minY = gridH, maxX = -1, maxY = -1;
        let valid = 0;
        for (let y = 0; y < gridH; y++) {
          const rowOff = y * gridW;
          for (let x = 0; x < gridW; x++) {
            if (depthGrid[rowOff + x] !== 0) {
              valid++;
              if (x < minX) minX = x;
              if (x > maxX) maxX = x;
              if (y < minY) minY = y;
              if (y > maxY) maxY = y;
            }
          }
        }
        if (count === 0) count = valid;
        activeRect = maxX >= minX ? [minX, minY, maxX - minX + 1, maxY - minY + 1] : [0, 0, 0, 0];
      }
    } else if (colorBw > 0 && colorBh > 0) {
      activeRect = [colorX0, colorY0, colorBw, colorBh];
    }

    const isColorJpeg = Boolean((flags & FLAG_V4_COLOR_JPEG) && colorBytes && colorBytes.byteLength > 0);
    const isIrGray = Boolean(flags & FLAG_V4_IR_GRAY);
    const rawRgb = (!isColorJpeg && (flags & FLAG_V4_HAS_RGB) && colorBytes && colorBytes.byteLength > 0)
      ? colorBytes
      : null;

    return {
      kind: 'depth',
      magic: 'CPV4',
      version,
      flags,
      sensorId,
      frameId,
      count,
      gridW,
      gridH,
      stepU,
      stepV,
      depthGrid,
      activeRect,
      depthBytes,
      depthRvl: isRvl,
      colorJpeg: isColorJpeg ? colorBytes : null,
      colorCrop: [colorX0, colorY0, colorBw, colorBh],
      colorBitmap: null,
      colorIrGray: isIrGray,
      // Sparse fields populated lazily only if a legacy CPU consumer requests them.
      u: null,
      v: null,
      indices: null,
      depthMm: null,
      noiseDeltaMm: null,
      ir16: null,
      rgb: rawRgb,
      normals: null,
      gravity,
      texture,
      uv: null,
      isDemo: false,
      frameKey,
    };
  }

  const flags = dv.getUint32(4, true);
  const sensorId = dv.getUint32(8, true);
  const frameId = dv.getUint32(12, true);
  const count = dv.getUint32(16, true);
  const frameKey =
    opts && opts.frameKey !== undefined && opts.frameKey !== null
      ? opts.frameKey
      : `${magic}:${sensorId}:${frameId}:${++_frameSeq}`;
  const scratch = !copy && opts
    ? (opts.scratch || (opts.pool && typeof opts.pool.acquire === 'function' ? opts.pool.acquire(sensorId) : null))
    : null;

  let off = HEADER_BYTES;

  if (magic === 'CPV1') {
    const posBytes = count * 12;
    if (off + posBytes > len) {
      return fail(`Truncated CPV1 positions (need ${posBytes} bytes, have ${len - off})`);
    }
    const positions = readF32(buf, base + off, count * 3, copy, scratch, 'positions');
    off += posBytes;

    let rgb = null;
    if (flags & FLAG_RGB) {
      const rgbBytes = count * 3;
      if (off + rgbBytes > len) return fail('Truncated CPV1 rgb block');
      rgb = readU8(buf, base + off, rgbBytes, copy);
      off += rgbBytes;
    }

    let gravity = null;
    if (flags & FLAG_GRAVITY) {
      if (off + 12 > len) return fail('Truncated CPV1 gravity block');
      gravity = [
        dv.getFloat32(off, true),
        dv.getFloat32(off + 4, true),
        dv.getFloat32(off + 8, true),
      ];
      off += 12;
    }

    let grid = null;
    if (flags & FLAG_GRID) {
      const gridBytes = 4 + count * 4;
      if (off + gridBytes > len) return fail('Truncated CPV1 grid block');
      const width = dv.getUint16(off, true);
      const height = dv.getUint16(off + 2, true);
      const indices = readU32(buf, base + off + 4, count, copy, scratch, 'indices');
      grid = { width, height, indices };
      off += gridBytes;
    }

    const tail = parseUvAndTexture(dv, buf, base, len, off, flags, count, copy, true, fail, scratch);
    if (!tail) return null;

    return {
      kind: 'xyz',
      magic: 'CPV1',
      sensorId,
      frameId,
      count,
      positions,
      rgb,
      gravity,
      grid,
      uv: tail.uv,
      texture: tail.texture,
      isDemo: false,
      frameKey,
    };
  }

  if (magic === 'CPV2') {
    if (off + CPV2_QUANT_BYTES > len) return fail('Truncated CPV2 quant block');
    const ox = dv.getFloat32(off, true);
    const oy = dv.getFloat32(off + 4, true);
    const oz = dv.getFloat32(off + 8, true);
    const scale = dv.getFloat32(off + 12, true);
    off += CPV2_QUANT_BYTES;

    const qBytes = count * 6;
    if (off + qBytes > len) {
      return fail(`Truncated CPV2 positions (need ${qBytes} bytes, have ${len - off})`);
    }
    const positions = count === 0 ? new Float32Array(0) : borrowTyped(scratch, 'positions', Float32Array, count * 3);
    if (count > 0) {
      const q = readU16(buf, base + off, count * 3, false, scratch, 'qTmp');
      for (let i = 0; i < count; i++) {
        const i3 = i * 3;
        positions[i3] = q[i3] * scale + ox;
        positions[i3 + 1] = q[i3 + 1] * scale + oy;
        positions[i3 + 2] = q[i3 + 2] * scale + oz;
      }
    }
    off += qBytes;

    let rgb = null;
    if (flags & FLAG_RGB) {
      const rgbBytes = count * 3;
      if (off + rgbBytes > len) return fail('Truncated CPV2 rgb block');
      rgb = readU8(buf, base + off, rgbBytes, copy);
      off += rgbBytes;
    }

    let gravity = null;
    if (flags & FLAG_GRAVITY) {
      if (off + 12 > len) return fail('Truncated CPV2 gravity block');
      gravity = [
        dv.getFloat32(off, true),
        dv.getFloat32(off + 4, true),
        dv.getFloat32(off + 8, true),
      ];
      off += 12;
    }

    let grid = null;
    if (flags & FLAG_GRID) {
      if (off + 4 > len) return fail('Truncated CPV2 grid header');
      const width = dv.getUint16(off, true);
      const height = dv.getUint16(off + 2, true);
      const totalCells = width * height;
      const bitmapLen = Math.ceil(totalCells / 8);
      if (off + 4 + bitmapLen > len) return fail('Truncated CPV2 grid bitmap');
      if (count > totalCells) {
        return fail(`CPV2 count (${count}) exceeds grid capacity (${totalCells})`);
      }
      const indices = decodeBitmapIndices(buf, base + off + 4, bitmapLen, totalCells, count, scratch);
      if (!indices) return fail('CPV2 grid bitmap popcount does not match frame count');
      grid = { width, height, indices };
      off += 4 + bitmapLen;
    }

    const tail = parseUvAndTexture(dv, buf, base, len, off, flags, count, copy, true, fail, scratch);
    if (!tail) return null;

    return {
      kind: 'xyz',
      magic: 'CPV2',
      sensorId,
      frameId,
      count,
      positions,
      rgb,
      gravity,
      grid,
      uv: tail.uv,
      texture: tail.texture,
      isDemo: false,
      frameKey,
    };
  }

  // CPV3: depth (uint16 mm) + step + LSB-first bitmap grid (+ optional rgb/gravity/texture).
  if (off + CPV3_STEP_BYTES > len) return fail('Truncated CPV3 step block');
  const stepU = dv.getUint16(off, true);
  const stepV = dv.getUint16(off + 2, true);
  if (stepU < 1 || stepV < 1) {
    return fail(`Invalid CPV3 grid step (${stepU}, ${stepV})`);
  }
  off += CPV3_STEP_BYTES;

  const depthBytes = count * 2;
  if (off + depthBytes > len) {
    return fail(`Truncated CPV3 depth block (need ${depthBytes} bytes, have ${len - off})`);
  }
  const depthMm = readU16(buf, base + off, count, copy, scratch, 'depthMm');
  off += depthBytes;

  let rgb = null;
  if (flags & FLAG_RGB) {
    const rgbBytes = count * 3;
    if (off + rgbBytes > len) return fail('Truncated CPV3 rgb block');
    rgb = readU8(buf, base + off, rgbBytes, copy);
    off += rgbBytes;
  }

  let gravity = null;
  if (flags & FLAG_GRAVITY) {
    if (off + 12 > len) return fail('Truncated CPV3 gravity block');
    gravity = [
      dv.getFloat32(off, true),
      dv.getFloat32(off + 4, true),
      dv.getFloat32(off + 8, true),
    ];
    off += 12;
  }

  let gridW = 0;
  let gridH = 0;
  let indices;
  let u;
  let v;
  if (flags & FLAG_GRID) {
    if (off + 4 > len) return fail('Truncated CPV3 grid header');
    gridW = dv.getUint16(off, true);
    gridH = dv.getUint16(off + 2, true);
    const totalCells = gridW * gridH;
    const bitmapLen = Math.ceil(totalCells / 8);
    if (off + 4 + bitmapLen > len) return fail('Truncated CPV3 grid bitmap');
    if (count > totalCells) {
      return fail(`CPV3 count (${count}) exceeds grid capacity (${totalCells})`);
    }
    const unpacked = decodeBitmapIndicesAndUv(
      buf, base + off + 4, bitmapLen, gridW, gridH, count, scratch
    );
    if (!unpacked) return fail('CPV3 grid bitmap popcount does not match frame count');
    indices = unpacked.indices;
    u = unpacked.u;
    v = unpacked.v;
    off += 4 + bitmapLen;
  } else if (count === 0) {
    indices = new Uint32Array(0);
    u = new Uint16Array(0);
    v = new Uint16Array(0);
  } else {
    return fail('CPV3 frame is missing required FLAG_GRID block');
  }

  // CPV3 does not carry relay-side UVs (contract: uv is null), but advance past
  // a UV block if FLAG_UV is ever set so a trailing texture block still aligns.
  const tail = parseUvAndTexture(dv, buf, base, len, off, flags, count, copy, false, fail, scratch);
  if (!tail) return null;

  return {
    kind: 'depth',
    magic: 'CPV3',
    sensorId,
    frameId,
    count,
    gridW,
    gridH,
    stepU,
    stepV,
    u,
    v,
    indices,
    depthMm,
    noiseDeltaMm: null,
    ir16: null,
    rgb,
    flags: null,
    normals: null,
    gravity,
    texture: tail.texture,
    uv: null,
    isDemo: false,
    frameKey,
  };
}

function clamp01(v) {
  return v <= 0 ? 0 : (v >= 1 ? 1 : v);
}

/**
 * Project a depth-optical 3D point `[x, y, z]` (metres) into normalized color
 * image UV `[u, v]` in `[0, 1]` (top-left origin), remapped into `crop`
 * `[u0, v0, u1, v1]`. Exact mirror of `central/preview_server.py`'s
 * `_project_color_uv` + `_remap_uv_to_crop`.
 */
export function projectColorUv(pDepthOpt, colorCalib, crop = [0, 0, 1, 1]) {
  const R = flattenR9(colorCalib.R);
  const t = colorCalib.t || [0, 0, 0];
  const x0 = pDepthOpt[0];
  const y0 = pDepthOpt[1];
  const z0 = pDepthOpt[2];

  const px = R[0] * x0 + R[1] * y0 + R[2] * z0 + t[0];
  const py = R[3] * x0 + R[4] * y0 + R[5] * z0 + t[1];
  const pz = R[6] * x0 + R[7] * y0 + R[8] * z0 + t[2];
  const z = pz !== 0.0 ? pz : 1e-9;
  const x = px / z;
  const y = py / z;

  const d = colorCalib.dist || [];
  const k1 = d[0] || 0;
  const k2 = d[1] || 0;
  const p1 = d[2] || 0;
  const p2 = d[3] || 0;
  const k3 = d[4] || 0;
  const k4 = d[5] || 0;
  const k5 = d[6] || 0;
  const k6 = d[7] || 0;

  const r2 = x * x + y * y;
  const r4 = r2 * r2;
  const r6 = r4 * r2;
  const den = 1.0 + k4 * r2 + k5 * r4 + k6 * r6;
  const radial = (1.0 + k1 * r2 + k2 * r4 + k3 * r6) / (den !== 0.0 ? den : 1.0);
  const xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
  const yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;

  const W = Number(colorCalib.w ?? colorCalib.width) || 1.0;
  const H = Number(colorCalib.h ?? colorCalib.height) || 1.0;
  let u = clamp01((colorCalib.fx * xd + colorCalib.cx) / W);
  let v = clamp01((colorCalib.fy * yd + colorCalib.cy) / H);

  if (crop) {
    const u0 = crop[0];
    const v0 = crop[1];
    const u1 = crop[2];
    const v1 = crop[3];
    if (u0 !== 0 || v0 !== 0 || u1 !== 1 || v1 !== 1) {
      const du = (u1 - u0) || 1e-6;
      const dv = (v1 - v0) || 1e-6;
      u = clamp01((u - u0) / du);
      v = clamp01((v - v0) / dv);
    }
  }

  return [u, v];
}

/**
 * Return a frame's gravity (down) vector in capture-world (`p_cap`) space.
 * `CPV3` (`kind: 'depth'`) carries pre-rig view-frame gravity, so it is rotated
 * by `calib.rig.R` when present. `CPV1`/`CPV2` are already in `p_cap` space.
 */
export function gravityToCapture(frame, calib = null) {
  if (!frame || !frame.gravity) return null;
  const g = frame.gravity;
  const gx = g[0];
  const gy = g[1];
  const gz = g[2];
  if (!Number.isFinite(gx) || !Number.isFinite(gy) || !Number.isFinite(gz)) {
    return null;
  }
  if (frame.kind === 'depth' && calib && calib.rig && calib.rig.R) {
    const R = flattenR9(calib.rig.R);
    return [
      R[0] * gx + R[1] * gy + R[2] * gz,
      R[3] * gx + R[4] * gy + R[5] * gz,
      R[6] * gx + R[7] * gy + R[8] * gz,
    ];
  }
  return [gx, gy, gz];
}

/**
 * Ensure CPU-side `p_cap`-space XYZ positions for any `NormalizedFrame`.
 *
 * - For `kind === 'xyz'` (`CPV1`/`CPV2`), returns `frame.positions` directly.
 * - For `kind === 'depth'` (`CPV3`/`K4AS`), unprojects through `calib.xyTable`
 *   and `composeGridToWorld(calib.extrinsic, calib.rig, null)`. Returns `null`
 *   when `count > 0` and calibration / `xyTable` is unavailable.
 *
 * `opts` may be a `Float32Array` (treated as `{ outPositions: opts }`) or:
 * - `outPositions`: reusable `Float32Array` (used when `length >= count * 3`;
 *   returned `positions` is a `subarray(0, outCount * 3)` when oversized).
 * - `noiseScale`: multiplier for `K4AS` `noiseDeltaMm` (default `1.0`).
 * - `skipFlying`: skip `K4AS` points with `flags[i] & 1` (default `false`).
 * - `unprojection`: `'brown-conrady' | 'pinhole'` (default `'brown-conrady'`).
 * - `computeUv`: compute `Uint16Array` UVs (`[0,1] * 65535`, remapped to crop)
 *   using `calib.color` (defaults to `Boolean(calib?.color && frame.texture)`).
 * - `crop`: optional `[u0, v0, u1, v1]` override for UV projection.
 *
 * Returns `{ positions, rgb, count, grid, uv, gravity }` (or `null`).
 */
/**
 * Lazily extract sparse `(u, v, indices, depthMm)` from a dense CPV4 `depthGrid`
 * ONLY when a legacy CPU consumer (floor snap, PLY export, voxels, feeds) needs it.
 * The WebGL2 GPU depth-texture pipeline reads `frame.depthGrid` directly with zero unpack.
 */
export function ensureDepthGridSparse(frame) {
  if (!frame || frame.kind !== 'depth' || !frame.depthGrid) return frame;
  if (frame.u && frame.v && frame.depthMm && frame.indices) return frame;
  const grid = frame.depthGrid;
  const gw = frame.gridW | 0;
  const gh = frame.gridH | 0;
  const total = gw * gh;
  if (total <= 0) {
    frame.u = new Uint16Array(0);
    frame.v = new Uint16Array(0);
    frame.indices = new Uint32Array(0);
    frame.depthMm = new Uint16Array(0);
    frame.count = 0;
    return frame;
  }
  let valid = 0;
  for (let i = 0; i < total; i++) {
    if (grid[i] !== 0) valid++;
  }
  const u = new Uint16Array(valid);
  const v = new Uint16Array(valid);
  const indices = new Uint32Array(valid);
  const depthMm = new Uint16Array(valid);
  let k = 0;
  for (let y = 0; y < gh; y++) {
    const rowOff = y * gw;
    for (let x = 0; x < gw; x++) {
      const idx = rowOff + x;
      const d = grid[idx];
      if (d !== 0) {
        u[k] = x;
        v[k] = y;
        indices[k] = idx;
        depthMm[k] = d;
        k++;
      }
    }
  }
  frame.u = u;
  frame.v = v;
  frame.indices = indices;
  frame.depthMm = depthMm;
  frame.count = valid;
  return frame;
}

export function ensureFrameXyz(frame, calib = null, opts = {}) {
  if (!frame) return null;
  const options = opts instanceof Float32Array ? { outPositions: opts } : (opts || {});
  const gravity = gravityToCapture(frame, calib);

  if (frame.kind === 'xyz') {
    return {
      positions: frame.positions,
      rgb: frame.rgb || null,
      count: frame.count,
      grid: frame.grid || null,
      uv: frame.uv || null,
      gravity,
    };
  }

  if (frame.kind !== 'depth') return null;
  if (frame.depthGrid && !frame.u) {
    ensureDepthGridSparse(frame);
  }

  const count = frame.count;
  const gridW = frame.gridW;
  const gridH = frame.gridH;
  const hasGridDims = gridW > 0 && gridH > 0;

  if (count === 0) {
    const outPos =
      options.outPositions instanceof Float32Array
        ? options.outPositions.subarray(0, 0)
        : new Float32Array(0);
    return {
      positions: outPos,
      rgb: frame.rgb ? new Uint8Array(0) : null,
      count: 0,
      grid: hasGridDims ? { width: gridW, height: gridH, indices: new Uint32Array(0) } : null,
      uv: null,
      gravity,
    };
  }

  const xyTable = ensureCalibXyTable(calib);
  if (!xyTable) return null;

  const noiseScale = options.noiseScale !== undefined ? options.noiseScale : 1.0;
  const skipFlying = Boolean(options.skipFlying);
  const usePinhole = options.unprojection === 'pinhole';
  const colorCalib = calib.color || null;
  const wantUv =
    options.computeUv !== undefined
      ? Boolean(options.computeUv && colorCalib)
      : Boolean(colorCalib && frame.texture);
  const crop = options.crop || (frame.texture && frame.texture.crop) || [0, 0, 1, 1];

  const m = composeGridToWorld(calib.extrinsic, calib.rig, null);
  const m0 = m[0], m1 = m[1], m2 = m[2];
  const m4 = m[4], m5 = m[5], m6 = m[6];
  const m8 = m[8], m9 = m[9], m10 = m[10];
  const m12 = m[12], m13 = m[13], m14 = m[14];

  const ext = calib.extrinsic;
  const extR = wantUv && ext && ext.R ? flattenR9(ext.R) : null;
  const extT = wantUv && ext && ext.t ? ext.t : null;

  const fullW = xyTable.width;
  const fullH = xyTable.height;
  const xy = xyTable.xy;
  const cx = calib.depth.cx;
  const cy = calib.depth.cy;
  const invFx = calib.depth.fx ? 1.0 / calib.depth.fx : 0;
  const invFy = calib.depth.fy ? 1.0 / calib.depth.fy : 0;

  const stepU = frame.stepU >= 1 ? frame.stepU : 1;
  const stepV = frame.stepV >= 1 ? frame.stepV : 1;
  const uArr = frame.u;
  const vArr = frame.v;
  const depthMm = frame.depthMm;
  const noiseDeltaMm = frame.noiseDeltaMm;
  const flags = frame.flags;
  const srcRgb = frame.rgb;
  const srcIndices = frame.indices;

  const posBuf =
    options.outPositions instanceof Float32Array && options.outPositions.length >= count * 3
      ? options.outPositions
      : new Float32Array(count * 3);
  const uvBuf = wantUv ? new Uint16Array(count * 2) : null;
  const pDepthScratch = wantUv ? [0, 0, 0] : null;

  // Lazily allocated only if at least one point is skipped (or srcIndices is null).
  let outRgb = null;
  let outIndices = hasGridDims && !srcIndices ? new Uint32Array(count) : null;
  let skipped = false;
  let outCount = 0;

  for (let i = 0; i < count; i++) {
    let keep = true;
    let zMm = 0;
    let fu = 0;
    let fv = 0;
    let o4 = 0;

    if (skipFlying && flags && (flags[i] & 1) !== 0) {
      keep = false;
    } else {
      const zc = depthMm[i];
      if (zc === 0) {
        keep = false;
      } else {
        zMm = noiseDeltaMm ? zc + noiseDeltaMm[i] * noiseScale : zc;
        if (!(zMm > 0) || !Number.isFinite(zMm)) {
          keep = false;
        } else {
          fu = uArr[i] * stepU;
          fv = vArr[i] * stepV;
          if (fu >= fullW || fv >= fullH) {
            keep = false;
          } else {
            o4 = (fv * fullW + fu) * 4;
            if (xy[o4 + 2] < 0.5) keep = false;
          }
        }
      }
    }

    if (!keep) {
      if (!skipped) {
        skipped = true;
        if (srcRgb) {
          outRgb = new Uint8Array(count * 3);
          if (outCount > 0) outRgb.set(srcRgb.subarray(0, outCount * 3));
        }
        if (hasGridDims && !outIndices) {
          outIndices = new Uint32Array(count);
          if (outCount > 0) outIndices.set(srcIndices.subarray(0, outCount));
        }
      }
      continue;
    }

    const zM = zMm * 0.001;
    const rx = usePinhole ? (fu - cx) * invFx : xy[o4];
    const ry = usePinhole ? (fv - cy) * invFy : xy[o4 + 1];
    const gx = rx * zM;
    const gy = ry * zM;
    const gz = zM;

    const d3 = outCount * 3;
    posBuf[d3] = m0 * gx + m4 * gy + m8 * gz + m12;
    posBuf[d3 + 1] = m1 * gx + m5 * gy + m9 * gz + m13;
    posBuf[d3 + 2] = m2 * gx + m6 * gy + m10 * gz + m14;

    if (wantUv) {
      if (extR) {
        pDepthScratch[0] = extR[0] * gx + extR[1] * gy + extR[2] * gz + extT[0];
        pDepthScratch[1] = extR[3] * gx + extR[4] * gy + extR[5] * gz + extT[1];
        pDepthScratch[2] = extR[6] * gx + extR[7] * gy + extR[8] * gz + extT[2];
      } else {
        pDepthScratch[0] = gx;
        pDepthScratch[1] = gy;
        pDepthScratch[2] = gz;
      }
      const puv = projectColorUv(pDepthScratch, colorCalib, crop);
      const d2 = outCount * 2;
      uvBuf[d2] = Math.round(puv[0] * 65535);
      uvBuf[d2 + 1] = Math.round(puv[1] * 65535);
    }

    if (skipped && outRgb) {
      const s3 = i * 3;
      outRgb[d3] = srcRgb[s3];
      outRgb[d3 + 1] = srcRgb[s3 + 1];
      outRgb[d3 + 2] = srcRgb[s3 + 2];
    }
    if (outIndices) {
      outIndices[outCount] = srcIndices ? srcIndices[i] : vArr[i] * gridW + uArr[i];
    }

    outCount++;
  }

  const positions =
    posBuf.length === outCount * 3 ? posBuf : posBuf.subarray(0, outCount * 3);
  const rgb = srcRgb
    ? (skipped ? outRgb.subarray(0, outCount * 3) : srcRgb)
    : null;
  const grid = hasGridDims
    ? {
        width: gridW,
        height: gridH,
        indices: outIndices ? outIndices.subarray(0, outCount) : srcIndices,
      }
    : null;
  const uv = uvBuf
    ? (uvBuf.length === outCount * 2 ? uvBuf : uvBuf.subarray(0, outCount * 2))
    : null;

  return { positions, rgb, count: outCount, grid, uv, gravity };
}
