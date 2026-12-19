// CPG1 binary format parser and encoder for canonical rigged 3D Gaussian
// Splatting (3DGS) human avatars.
//
// Little-endian wire layout (matches central/avatar_3dgs.py):
//   Header (32 bytes, <4sHHIIIIII):
//     0..3:   magic        "CPG1"
//     4..5:   version      uint16 = 1
//     6..7:   flags        uint16 (bit0 = has_normals, bit1 = has_rig)
//     8..11:  numGaussians uint32
//     12..15: numBones     uint32
//     16..19: metaLen      uint32 (raw UTF-8 JSON byte length)
//     20..23: recordStride uint32 = 56
//     24..27: reserved0    uint32 = 0
//     28..31: reserved1    uint32 = 0
//   Meta JSON (metaPadded = align4(metaLen) bytes, zero-padded):
//     { id, name, tier, backend, created_at, source_take, bone_names,
//       bone_parents, rest_joints, rest_bones, bounds, metrics }
//   Records (numGaussians * 56 bytes, 4-byte aligned):
//     0..11:  float32 x, y, z          (canonical Y-up meters)
//     12..23: float32 sx, sy, sz       (linear std-dev in meters, > 0)
//     24..39: float32 qx, qy, qz, qw   (unit quat, local -> canonical)
//     40..43: uint8   r, g, b, opacity (sRGB 0..255, linear alpha 0..255)
//     44..47: uint8   b0, b1, b2, b3   (top-4 LBS bone indices)
//     48..51: uint8   w0, w1, w2, w3   (top-4 LBS weights, renormalize by sum)
//     52..55: int8    nx, ny, nz       (unit normal * 127), uint8 conf (0..255)

export const CPG1_MAGIC = 'CPG1';
export const CPG1_VERSION = 1;
export const CPG1_HEADER_BYTES = 32;
export const CPG1_RECORD_STRIDE = 56;
export const CPG1_FLAG_HAS_NORMALS = 1 << 0;
export const CPG1_FLAG_HAS_RIG = 1 << 1;

const DEFAULT_MAX_GAUSSIANS = 2_000_000;
const DEFAULT_MAX_BONES = 64;
const DEFAULT_MAX_META_BYTES = 16 * 1024 * 1024;

const IS_LITTLE_ENDIAN = (() => {
  const b = new ArrayBuffer(4);
  new Uint32Array(b)[0] = 0x01020304;
  return new Uint8Array(b)[0] === 0x04;
})();

const _utf8Decoder = new TextDecoder('utf-8', { fatal: true });
const _utf8Encoder = new TextEncoder();

function align4(n) {
  // Overflow-safe 4-byte rounding for unsigned 32-bit values in IEEE-754 double.
  return n + ((4 - (n % 4)) & 3);
}

function clampByte(v) {
  if (!Number.isFinite(v)) return 0;
  const r = Math.round(v);
  return r < 0 ? 0 : (r > 255 ? 255 : r);
}

function clampI8(v) {
  if (!Number.isFinite(v)) return 0;
  const r = Math.round(v);
  return r < -128 ? -128 : (r > 127 ? 127 : r);
}

function toBufferSlice(input, opts) {
  let buffer;
  let baseOffset = 0;
  let baseLength = 0;

  if (input instanceof ArrayBuffer ||
      (typeof SharedArrayBuffer !== 'undefined' && input instanceof SharedArrayBuffer)) {
    buffer = input;
    baseOffset = 0;
    baseLength = input.byteLength;
  } else if (ArrayBuffer.isView(input)) {
    buffer = input.buffer;
    baseOffset = input.byteOffset;
    baseLength = input.byteLength;
  } else {
    throw new TypeError('parseCpg1 expects an ArrayBuffer or ArrayBufferView');
  }

  const relOffset = opts.byteOffset !== undefined ? opts.byteOffset : 0;
  if (!Number.isInteger(relOffset) || relOffset < 0 || relOffset > baseLength) {
    throw new RangeError(`CPG1 invalid byteOffset: ${relOffset} (available ${baseLength})`);
  }
  const avail = baseLength - relOffset;
  const length = opts.byteLength !== undefined ? opts.byteLength : avail;
  if (!Number.isInteger(length) || length < 0 || length > avail) {
    throw new RangeError(`CPG1 invalid byteLength: ${length} (available ${avail})`);
  }
  return { buffer, offset: baseOffset + relOffset, length };
}

/**
 * Parse a CPG1 binary avatar buffer into compact typed arrays.
 *
 * @param {ArrayBuffer|ArrayBufferView} arrayBuffer
 * @param {object} [opts]
 * @param {number} [opts.byteOffset=0]
 * @param {number} [opts.byteLength]
 * @param {number} [opts.maxGaussians=2000000]
 * @param {number} [opts.maxBones=64]
 * @param {number} [opts.maxMetaBytes=16777216]
 * @param {boolean} [opts.strict=false] Reject trailing bytes, non-zero reserved/padding,
 *   non-finite positions/scales/quats, and non-positive scales.
 * @param {boolean} [opts.strictLength=false] Reject trailing bytes after the last record.
 * @returns {{
 *   header: object,
 *   meta: object,
 *   count: number,
 *   numBones: number,
 *   positions: Float32Array,
 *   scales: Float32Array,
 *   quats: Float32Array,
 *   rgba: Uint8Array,
 *   boneIdx: Uint8Array,
 *   boneWeights: Uint8Array,
 *   normals: Int8Array,
 *   confidence: Uint8Array,
 * }}
 */
export function parseCpg1(arrayBuffer, opts = {}) {
  const o = opts || {};
  const strict = Boolean(o.strict);
  const strictLength = strict || Boolean(o.strictLength);
  const maxGaussians = Number.isFinite(o.maxGaussians) ? o.maxGaussians : DEFAULT_MAX_GAUSSIANS;
  const maxBones = Number.isFinite(o.maxBones) ? o.maxBones : DEFAULT_MAX_BONES;
  const maxMetaBytes = Number.isFinite(o.maxMetaBytes) ? o.maxMetaBytes : DEFAULT_MAX_META_BYTES;

  const { buffer, offset, length } = toBufferSlice(arrayBuffer, o);
  if (length < CPG1_HEADER_BYTES) {
    throw new RangeError(
      `CPG1 truncated header: got ${length} bytes, need at least ${CPG1_HEADER_BYTES}`
    );
  }

  const dv = new DataView(buffer, offset, length);
  const magic = String.fromCharCode(
    dv.getUint8(0),
    dv.getUint8(1),
    dv.getUint8(2),
    dv.getUint8(3)
  );
  if (magic !== CPG1_MAGIC) {
    throw new Error(`CPG1 invalid magic: expected "${CPG1_MAGIC}", got ${JSON.stringify(magic)}`);
  }

  const version = dv.getUint16(4, true);
  if (version !== CPG1_VERSION) {
    throw new Error(`CPG1 unsupported version: expected ${CPG1_VERSION}, got ${version}`);
  }

  const flags = dv.getUint16(6, true);
  const numGaussians = dv.getUint32(8, true);
  const numBones = dv.getUint32(12, true);
  const metaLen = dv.getUint32(16, true);
  const recordStride = dv.getUint32(20, true);
  const reserved0 = dv.getUint32(24, true);
  const reserved1 = dv.getUint32(28, true);

  if (recordStride !== CPG1_RECORD_STRIDE) {
    throw new Error(
      `CPG1 invalid recordStride: expected ${CPG1_RECORD_STRIDE}, got ${recordStride}`
    );
  }
  if (strict && (reserved0 !== 0 || reserved1 !== 0)) {
    throw new Error(`CPG1 non-zero reserved header fields: (${reserved0}, ${reserved1})`);
  }
  if (numGaussians > maxGaussians) {
    throw new RangeError(
      `CPG1 numGaussians ${numGaussians} exceeds maxGaussians (${maxGaussians})`
    );
  }
  if (numBones > maxBones) {
    throw new RangeError(`CPG1 numBones ${numBones} exceeds maxBones (${maxBones})`);
  }
  if (metaLen > maxMetaBytes) {
    throw new RangeError(`CPG1 metaLen ${metaLen} exceeds maxMetaBytes (${maxMetaBytes})`);
  }

  const metaPadded = align4(metaLen);
  const recordsOffset = CPG1_HEADER_BYTES + metaPadded;
  if (length < recordsOffset) {
    throw new RangeError(
      `CPG1 truncated metadata: got ${length} bytes, need at least ${recordsOffset}`
    );
  }

  const recordsBytes = numGaussians * recordStride;
  const expectedBytes = recordsOffset + recordsBytes;
  if (length < expectedBytes) {
    throw new RangeError(
      `CPG1 truncated records: got ${length} bytes, expected ${expectedBytes} ` +
      `(${numGaussians} * ${recordStride} + ${recordsOffset})`
    );
  }
  if (strictLength && length !== expectedBytes) {
    throw new RangeError(
      `CPG1 unexpected trailing bytes: got ${length} bytes, expected ${expectedBytes}`
    );
  }

  if (strict) {
    for (let i = metaLen; i < metaPadded; i++) {
      if (dv.getUint8(CPG1_HEADER_BYTES + i) !== 0) {
        throw new Error(`CPG1 non-zero metadata padding byte at offset ${CPG1_HEADER_BYTES + i}`);
      }
    }
  }

  let meta = {};
  if (metaLen > 0) {
    const metaBytes = new Uint8Array(buffer, offset + CPG1_HEADER_BYTES, metaLen);
    let metaText;
    try {
      metaText = _utf8Decoder.decode(metaBytes);
    } catch (err) {
      throw new Error(`CPG1 invalid UTF-8 in metadata: ${err && err.message ? err.message : err}`);
    }
    try {
      meta = JSON.parse(metaText);
    } catch (err) {
      throw new Error(`CPG1 invalid JSON in metadata: ${err && err.message ? err.message : err}`);
    }
    if (!meta || typeof meta !== 'object' || Array.isArray(meta)) {
      throw new Error('CPG1 metadata JSON must be a non-null object');
    }
  }

  const hasNormals = (flags & CPG1_FLAG_HAS_NORMALS) !== 0;
  const hasRig = (flags & CPG1_FLAG_HAS_RIG) !== 0;

  if (strict && hasRig && Array.isArray(meta.rest_bones) && meta.rest_bones.length !== numBones) {
    throw new Error(
      `CPG1 metadata rest_bones length (${meta.rest_bones.length}) !== header numBones (${numBones})`
    );
  }

  const count = numGaussians;
  const positions = new Float32Array(count * 3);
  const scales = new Float32Array(count * 3);
  const quats = new Float32Array(count * 4);
  const rgba = new Uint8Array(count * 4);
  const boneIdx = new Uint8Array(count * 4);
  const boneWeights = new Uint8Array(count * 4);
  const normals = new Int8Array(count * 3);
  const confidence = new Uint8Array(count);

  const absRecOffset = offset + recordsOffset;
  const checkBones = hasRig && numBones > 0;

  if (count > 0 && IS_LITTLE_ENDIAN && (absRecOffset & 3) === 0) {
    const f32 = new Float32Array(buffer, absRecOffset, count * 14);
    const u8 = new Uint8Array(buffer, absRecOffset, recordsBytes);
    const i8 = new Int8Array(buffer, absRecOffset, recordsBytes);

    for (let i = 0; i < count; i++) {
      const fo = i * 14;
      const bo = i * 56;
      const i3 = i * 3;
      const i4 = i * 4;

      const px = f32[fo];
      const py = f32[fo + 1];
      const pz = f32[fo + 2];
      const sx = f32[fo + 3];
      const sy = f32[fo + 4];
      const sz = f32[fo + 5];
      const qx = f32[fo + 6];
      const qy = f32[fo + 7];
      const qz = f32[fo + 8];
      const qw = f32[fo + 9];

      positions[i3] = px;
      positions[i3 + 1] = py;
      positions[i3 + 2] = pz;

      scales[i3] = sx;
      scales[i3 + 1] = sy;
      scales[i3 + 2] = sz;

      quats[i4] = qx;
      quats[i4 + 1] = qy;
      quats[i4 + 2] = qz;
      quats[i4 + 3] = qw;

      rgba[i4] = u8[bo + 40];
      rgba[i4 + 1] = u8[bo + 41];
      rgba[i4 + 2] = u8[bo + 42];
      rgba[i4 + 3] = u8[bo + 43];

      const b0 = u8[bo + 44];
      const b1 = u8[bo + 45];
      const b2 = u8[bo + 46];
      const b3 = u8[bo + 47];
      const w0 = u8[bo + 48];
      const w1 = u8[bo + 49];
      const w2 = u8[bo + 50];
      const w3 = u8[bo + 51];

      if (checkBones && (
        (w0 > 0 && b0 >= numBones) ||
        (w1 > 0 && b1 >= numBones) ||
        (w2 > 0 && b2 >= numBones) ||
        (w3 > 0 && b3 >= numBones)
      )) {
        throw new RangeError(
          `CPG1 record ${i} bone index out of range [${b0},${b1},${b2},${b3}] for numBones=${numBones}`
        );
      }

      if (strict) {
        if (!Number.isFinite(px) || !Number.isFinite(py) || !Number.isFinite(pz)) {
          throw new RangeError(`CPG1 record ${i} has non-finite position`);
        }
        if (!(sx > 0 && sy > 0 && sz > 0) ||
            !Number.isFinite(sx) || !Number.isFinite(sy) || !Number.isFinite(sz)) {
          throw new RangeError(`CPG1 record ${i} has invalid scale (${sx}, ${sy}, ${sz})`);
        }
        if (!Number.isFinite(qx) || !Number.isFinite(qy) ||
            !Number.isFinite(qz) || !Number.isFinite(qw)) {
          throw new RangeError(`CPG1 record ${i} has non-finite quaternion`);
        }
      }

      boneIdx[i4] = b0;
      boneIdx[i4 + 1] = b1;
      boneIdx[i4 + 2] = b2;
      boneIdx[i4 + 3] = b3;

      boneWeights[i4] = w0;
      boneWeights[i4 + 1] = w1;
      boneWeights[i4 + 2] = w2;
      boneWeights[i4 + 3] = w3;

      normals[i3] = i8[bo + 52];
      normals[i3 + 1] = i8[bo + 53];
      normals[i3 + 2] = i8[bo + 54];
      confidence[i] = u8[bo + 55];
    }
  } else if (count > 0) {
    // Unaligned byteOffset or big-endian fallback.
    for (let i = 0; i < count; i++) {
      const bo = recordsOffset + i * 56;
      const i3 = i * 3;
      const i4 = i * 4;

      const px = dv.getFloat32(bo, true);
      const py = dv.getFloat32(bo + 4, true);
      const pz = dv.getFloat32(bo + 8, true);
      const sx = dv.getFloat32(bo + 12, true);
      const sy = dv.getFloat32(bo + 16, true);
      const sz = dv.getFloat32(bo + 20, true);
      const qx = dv.getFloat32(bo + 24, true);
      const qy = dv.getFloat32(bo + 28, true);
      const qz = dv.getFloat32(bo + 32, true);
      const qw = dv.getFloat32(bo + 36, true);

      positions[i3] = px;
      positions[i3 + 1] = py;
      positions[i3 + 2] = pz;

      scales[i3] = sx;
      scales[i3 + 1] = sy;
      scales[i3 + 2] = sz;

      quats[i4] = qx;
      quats[i4 + 1] = qy;
      quats[i4 + 2] = qz;
      quats[i4 + 3] = qw;

      rgba[i4] = dv.getUint8(bo + 40);
      rgba[i4 + 1] = dv.getUint8(bo + 41);
      rgba[i4 + 2] = dv.getUint8(bo + 42);
      rgba[i4 + 3] = dv.getUint8(bo + 43);

      const b0 = dv.getUint8(bo + 44);
      const b1 = dv.getUint8(bo + 45);
      const b2 = dv.getUint8(bo + 46);
      const b3 = dv.getUint8(bo + 47);
      const w0 = dv.getUint8(bo + 48);
      const w1 = dv.getUint8(bo + 49);
      const w2 = dv.getUint8(bo + 50);
      const w3 = dv.getUint8(bo + 51);

      if (checkBones && (
        (w0 > 0 && b0 >= numBones) ||
        (w1 > 0 && b1 >= numBones) ||
        (w2 > 0 && b2 >= numBones) ||
        (w3 > 0 && b3 >= numBones)
      )) {
        throw new RangeError(
          `CPG1 record ${i} bone index out of range [${b0},${b1},${b2},${b3}] for numBones=${numBones}`
        );
      }

      if (strict) {
        if (!Number.isFinite(px) || !Number.isFinite(py) || !Number.isFinite(pz)) {
          throw new RangeError(`CPG1 record ${i} has non-finite position`);
        }
        if (!(sx > 0 && sy > 0 && sz > 0) ||
            !Number.isFinite(sx) || !Number.isFinite(sy) || !Number.isFinite(sz)) {
          throw new RangeError(`CPG1 record ${i} has invalid scale (${sx}, ${sy}, ${sz})`);
        }
        if (!Number.isFinite(qx) || !Number.isFinite(qy) ||
            !Number.isFinite(qz) || !Number.isFinite(qw)) {
          throw new RangeError(`CPG1 record ${i} has non-finite quaternion`);
        }
      }

      boneIdx[i4] = b0;
      boneIdx[i4 + 1] = b1;
      boneIdx[i4 + 2] = b2;
      boneIdx[i4 + 3] = b3;

      boneWeights[i4] = w0;
      boneWeights[i4 + 1] = w1;
      boneWeights[i4 + 2] = w2;
      boneWeights[i4 + 3] = w3;

      normals[i3] = dv.getInt8(bo + 52);
      normals[i3 + 1] = dv.getInt8(bo + 53);
      normals[i3 + 2] = dv.getInt8(bo + 54);
      confidence[i] = dv.getUint8(bo + 55);
    }
  }

  const header = {
    magic,
    version,
    flags,
    hasNormals,
    hasRig,
    numGaussians,
    numBones,
    metaLen,
    metaPadded,
    recordStride,
    reserved0,
    reserved1,
    byteLength: expectedBytes,
  };

  return {
    header,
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

/**
 * Encode a canonical 3DGS avatar into a little-endian CPG1 ArrayBuffer.
 *
 * `normals` may be an `Int8Array` (already quantized as `unit * 127`) or a
 * `Float32Array` / `Float64Array` / `Array` of floats in `[-1, 1]` (quantized
 * to `round(clamp(v, -1, 1) * 127)`).
 */
export function encodeCpg1(avatar = {}) {
  if (!avatar || typeof avatar !== 'object') {
    throw new TypeError('encodeCpg1 expects an avatar object');
  }
  const {
    meta = {},
    positions,
    scales,
    quats,
    rgba = null,
    boneIdx = null,
    boneWeights = null,
    normals = null,
    confidence = null,
  } = avatar;

  let count = avatar.count;
  if (count === undefined || count === null) {
    if (!positions) {
      count = 0;
    } else if (positions.length % 3 !== 0) {
      throw new RangeError(`encodeCpg1 positions length (${positions.length}) must be a multiple of 3`);
    } else {
      count = positions.length / 3;
    }
  }
  if (!Number.isInteger(count) || count < 0 || count > 0xffffffff) {
    throw new RangeError(`encodeCpg1 invalid count: ${count}`);
  }

  if (count > 0) {
    if (!positions || positions.length < count * 3) {
      throw new RangeError(`encodeCpg1 positions requires at least ${count * 3} elements`);
    }
    if (!scales || scales.length < count * 3) {
      throw new RangeError(`encodeCpg1 scales requires at least ${count * 3} elements`);
    }
    if (!quats || quats.length < count * 4) {
      throw new RangeError(`encodeCpg1 quats requires at least ${count * 4} elements`);
    }
    if (rgba && rgba.length < count * 4) {
      throw new RangeError(`encodeCpg1 rgba requires at least ${count * 4} elements`);
    }
    if (boneIdx && boneIdx.length < count * 4) {
      throw new RangeError(`encodeCpg1 boneIdx requires at least ${count * 4} elements`);
    }
    if (boneWeights && boneWeights.length < count * 4) {
      throw new RangeError(`encodeCpg1 boneWeights requires at least ${count * 4} elements`);
    }
    if (normals && normals.length < count * 3) {
      throw new RangeError(`encodeCpg1 normals requires at least ${count * 3} elements`);
    }
    if (confidence && confidence.length < count) {
      throw new RangeError(`encodeCpg1 confidence requires at least ${count} elements`);
    }
  }

  const safeMeta = (meta && typeof meta === 'object' && !Array.isArray(meta)) ? meta : {};
  let numBones = avatar.numBones;
  if (numBones === undefined || numBones === null) {
    if (Array.isArray(safeMeta.rest_bones)) numBones = safeMeta.rest_bones.length;
    else if (Array.isArray(safeMeta.bone_names)) numBones = safeMeta.bone_names.length;
    else numBones = 0;
  }
  if (!Number.isInteger(numBones) || numBones < 0 || numBones > 0xffffffff) {
    throw new RangeError(`encodeCpg1 invalid numBones: ${numBones}`);
  }

  let flags = avatar.flags;
  if (flags === undefined || flags === null) {
    flags = (normals ? CPG1_FLAG_HAS_NORMALS : 0) |
      ((numBones > 0 || (boneIdx && boneWeights)) ? CPG1_FLAG_HAS_RIG : 0);
  }
  flags &= 0xffff;

  const metaBytes = _utf8Encoder.encode(JSON.stringify(safeMeta));
  const metaLen = metaBytes.byteLength;
  const metaPadded = align4(metaLen);
  const recordsOffset = CPG1_HEADER_BYTES + metaPadded;
  const totalBytes = recordsOffset + count * CPG1_RECORD_STRIDE;

  const out = new ArrayBuffer(totalBytes); // zero-initialized (covers meta padding)
  const dv = new DataView(out);
  dv.setUint8(0, 0x43); // 'C'
  dv.setUint8(1, 0x50); // 'P'
  dv.setUint8(2, 0x47); // 'G'
  dv.setUint8(3, 0x31); // '1'
  dv.setUint16(4, CPG1_VERSION, true);
  dv.setUint16(6, flags, true);
  dv.setUint32(8, count, true);
  dv.setUint32(12, numBones, true);
  dv.setUint32(16, metaLen, true);
  dv.setUint32(20, CPG1_RECORD_STRIDE, true);
  dv.setUint32(24, 0, true);
  dv.setUint32(28, 0, true);

  if (metaLen > 0) {
    new Uint8Array(out, CPG1_HEADER_BYTES, metaLen).set(metaBytes);
  }

  const normalsAreI8 = normals instanceof Int8Array;
  const encodeNorm = (v) => {
    if (normalsAreI8) return v;
    if (!Number.isFinite(v)) return 0;
    const c = v < -1 ? -1 : (v > 1 ? 1 : v);
    return clampI8(c * 127);
  };

  if (count > 0 && IS_LITTLE_ENDIAN) {
    const f32 = new Float32Array(out, recordsOffset, count * 14);
    const u8 = new Uint8Array(out, recordsOffset, count * CPG1_RECORD_STRIDE);
    const i8 = new Int8Array(out, recordsOffset, count * CPG1_RECORD_STRIDE);

    for (let i = 0; i < count; i++) {
      const fo = i * 14;
      const bo = i * 56;
      const i3 = i * 3;
      const i4 = i * 4;

      f32[fo] = positions[i3];
      f32[fo + 1] = positions[i3 + 1];
      f32[fo + 2] = positions[i3 + 2];

      f32[fo + 3] = scales[i3];
      f32[fo + 4] = scales[i3 + 1];
      f32[fo + 5] = scales[i3 + 2];

      f32[fo + 6] = quats[i4];
      f32[fo + 7] = quats[i4 + 1];
      f32[fo + 8] = quats[i4 + 2];
      f32[fo + 9] = quats[i4 + 3];

      if (rgba) {
        u8[bo + 40] = clampByte(rgba[i4]);
        u8[bo + 41] = clampByte(rgba[i4 + 1]);
        u8[bo + 42] = clampByte(rgba[i4 + 2]);
        u8[bo + 43] = clampByte(rgba[i4 + 3]);
      } else {
        u8[bo + 40] = 255;
        u8[bo + 41] = 255;
        u8[bo + 42] = 255;
        u8[bo + 43] = 255;
      }

      if (boneIdx) {
        u8[bo + 44] = clampByte(boneIdx[i4]);
        u8[bo + 45] = clampByte(boneIdx[i4 + 1]);
        u8[bo + 46] = clampByte(boneIdx[i4 + 2]);
        u8[bo + 47] = clampByte(boneIdx[i4 + 3]);
      }

      if (boneWeights) {
        u8[bo + 48] = clampByte(boneWeights[i4]);
        u8[bo + 49] = clampByte(boneWeights[i4 + 1]);
        u8[bo + 50] = clampByte(boneWeights[i4 + 2]);
        u8[bo + 51] = clampByte(boneWeights[i4 + 3]);
      } else {
        u8[bo + 48] = 255;
      }

      if (normals) {
        i8[bo + 52] = encodeNorm(normals[i3]);
        i8[bo + 53] = encodeNorm(normals[i3 + 1]);
        i8[bo + 54] = encodeNorm(normals[i3 + 2]);
      } else {
        i8[bo + 54] = 127;
      }

      u8[bo + 55] = confidence ? clampByte(confidence[i]) : 255;
    }
  } else if (count > 0) {
    for (let i = 0; i < count; i++) {
      const bo = recordsOffset + i * 56;
      const i3 = i * 3;
      const i4 = i * 4;

      dv.setFloat32(bo, positions[i3], true);
      dv.setFloat32(bo + 4, positions[i3 + 1], true);
      dv.setFloat32(bo + 8, positions[i3 + 2], true);

      dv.setFloat32(bo + 12, scales[i3], true);
      dv.setFloat32(bo + 16, scales[i3 + 1], true);
      dv.setFloat32(bo + 20, scales[i3 + 2], true);

      dv.setFloat32(bo + 24, quats[i4], true);
      dv.setFloat32(bo + 28, quats[i4 + 1], true);
      dv.setFloat32(bo + 32, quats[i4 + 2], true);
      dv.setFloat32(bo + 36, quats[i4 + 3], true);

      dv.setUint8(bo + 40, rgba ? clampByte(rgba[i4]) : 255);
      dv.setUint8(bo + 41, rgba ? clampByte(rgba[i4 + 1]) : 255);
      dv.setUint8(bo + 42, rgba ? clampByte(rgba[i4 + 2]) : 255);
      dv.setUint8(bo + 43, rgba ? clampByte(rgba[i4 + 3]) : 255);

      dv.setUint8(bo + 44, boneIdx ? clampByte(boneIdx[i4]) : 0);
      dv.setUint8(bo + 45, boneIdx ? clampByte(boneIdx[i4 + 1]) : 0);
      dv.setUint8(bo + 46, boneIdx ? clampByte(boneIdx[i4 + 2]) : 0);
      dv.setUint8(bo + 47, boneIdx ? clampByte(boneIdx[i4 + 3]) : 0);

      dv.setUint8(bo + 48, boneWeights ? clampByte(boneWeights[i4]) : 255);
      dv.setUint8(bo + 49, boneWeights ? clampByte(boneWeights[i4 + 1]) : 0);
      dv.setUint8(bo + 50, boneWeights ? clampByte(boneWeights[i4 + 2]) : 0);
      dv.setUint8(bo + 51, boneWeights ? clampByte(boneWeights[i4 + 3]) : 0);

      dv.setInt8(bo + 52, normals ? encodeNorm(normals[i3]) : 0);
      dv.setInt8(bo + 53, normals ? encodeNorm(normals[i3 + 1]) : 0);
      dv.setInt8(bo + 54, normals ? encodeNorm(normals[i3 + 2]) : 127);
      dv.setUint8(bo + 55, confidence ? clampByte(confidence[i]) : 255);
    }
  }

  return out;
}
