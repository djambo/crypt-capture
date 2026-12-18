// Zero-dependency Andrew Wilson RVL (ISS 2017) depth decoder/encoder in JS.
// Bit-exact with `protocol/_fast_rvl.c` and `protocol/rvl.py`.
//
// Format: stream of little-endian uint32 words packed MSB-first with 4-bit
// variable-length-encoded (VLE) nibbles (bit 3 = continuation, bits 0..2 = 3
// payload bits, LSB-first across nibbles):
//   repeat until numPixels filled:
//     zeros    = decodeVle()   // run of 0 mm invalid pixels
//     nonzeros = decodeVle()   // run of valid pixels
//     for k in 0..nonzeros-1:
//       zz    = decodeVle()    // zigzag-encoded delta from previous valid pixel
//       delta = (zz >>> 1) ^ -(zz & 1)
//       prev  = (prev + delta) & 0xFFFF
//       out[pos++] = prev

/**
 * Decode an RVL-compressed depth buffer into a `Uint16Array` of length `numPixels`,
 * also returning `{ depth, validCount, ok, minX, minY, maxX, maxY }` when `gridW`
 * is provided (single pass, zero extra scans).
 *
 * @param {Uint8Array|ArrayBuffer} input
 * @param {number} numPixels
 * @param {Uint16Array|null} [outU16]
 * @param {number} [gridW]
 */
export function decompressRvlWithStats(input, numPixels, outU16 = null, gridW = 0) {
  const n = numPixels | 0;
  const out =
    outU16 && outU16.length >= n
      ? (outU16.length === n ? outU16 : outU16.subarray(0, n))
      : new Uint16Array(Math.max(0, n));

  if (n <= 0) {
    return { depth: out, validCount: 0, ok: true, minX: 0, minY: 0, maxX: -1, maxY: -1 };
  }
  if (!input) {
    out.fill(0);
    return { depth: out, validCount: 0, ok: false, minX: 0, minY: 0, maxX: -1, maxY: -1 };
  }

  let bytes;
  if (input instanceof Uint8Array) {
    bytes = input;
  } else if (input instanceof ArrayBuffer) {
    bytes = new Uint8Array(input);
  } else if (ArrayBuffer.isView(input)) {
    bytes = new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  } else {
    out.fill(0);
    return { depth: out, validCount: 0, ok: false, minX: 0, minY: 0, maxX: -1, maxY: -1 };
  }

  const wordCount = bytes.byteLength >>> 2;
  // Fast path: direct Uint32Array word reads when 4-byte aligned (always true in CPV4).
  const aligned = (bytes.byteOffset & 3) === 0;
  const words = aligned ? new Uint32Array(bytes.buffer, bytes.byteOffset, wordCount) : null;
  const dv = aligned ? null : new DataView(bytes.buffer, bytes.byteOffset, wordCount << 2);

  let wordIdx = 0;
  let word = 0;
  let nibbles = 0;
  let pos = 0;
  let previous = 0;
  let validCount = 0;

  const trackBbox = (gridW | 0) > 0;
  const w = gridW | 0;
  let minX = w;
  let minY = 0x7fffffff;
  let maxX = -1;
  let maxY = -1;

  // Inline VLE decode loop (returns -1 on truncated / corrupt stream).
  const decodeVle = () => {
    let value = 0;
    let bits = 29;
    while (true) {
      if (nibbles === 0) {
        if (wordIdx >= wordCount) return -1;
        word = words ? words[wordIdx++] : dv.getUint32((wordIdx++) << 2, true);
        nibbles = 8;
      }
      const nibble = (word & 0xf0000000) >>> 0;
      const shifted = (nibble << 1) >>> 0;
      if (bits >= 0) {
        value = (value | (shifted >>> bits)) >>> 0;
      } else {
        value = (value | (shifted << -bits)) >>> 0;
      }
      word = (word << 4) >>> 0;
      nibbles--;
      bits -= 3;
      if ((nibble & 0x80000000) === 0) {
        return value;
      }
      if (bits < -32) return -1;
    }
  };

  while (pos < n) {
    const zeros = decodeVle();
    if (zeros < 0) {
      out.fill(0, pos, n);
      return { depth: out, validCount, ok: false, minX, minY, maxX, maxY };
    }
    const z = zeros > (n - pos) ? (n - pos) : zeros;
    if (z > 0) {
      out.fill(0, pos, pos + z);
      pos += z;
    }
    if (pos >= n) break;

    const nonzeros = decodeVle();
    if (nonzeros < 0) {
      out.fill(0, pos, n);
      return { depth: out, validCount, ok: false, minX, minY, maxX, maxY };
    }
    const nz = nonzeros > (n - pos) ? (n - pos) : nonzeros;
    const endPos = pos + nz;
    let row = trackBbox ? ((pos / w) | 0) : 0;
    let col = trackBbox ? (pos - row * w) : 0;
    for (let p = pos; p < endPos; p++) {
      // Inlined VLE decode (hot inner loop: eliminates closure overhead in V8).
      let zz = 0;
      let bits = 29;
      while (true) {
        if (nibbles === 0) {
          if (wordIdx >= wordCount) {
            out.fill(0, p, n);
            return { depth: out, validCount, ok: false, minX, minY, maxX, maxY };
          }
          word = words ? words[wordIdx++] : dv.getUint32((wordIdx++) << 2, true);
          nibbles = 8;
        }
        const nibble = (word & 0xf0000000) >>> 0;
        const shifted = (nibble << 1) >>> 0;
        zz = (zz | (bits >= 0 ? (shifted >>> bits) : (shifted << -bits))) >>> 0;
        word = (word << 4) >>> 0;
        nibbles--;
        bits -= 3;
        if ((nibble & 0x80000000) === 0) break;
        if (bits < -32) {
          out.fill(0, p, n);
          return { depth: out, validCount, ok: false, minX, minY, maxX, maxY };
        }
      }
      const delta = (zz >>> 1) ^ -(zz & 1);
      previous = (previous + delta) & 0xffff;
      out[p] = previous;
      if (previous !== 0) {
        validCount++;
        if (trackBbox) {
          if (col < minX) minX = col;
          if (col > maxX) maxX = col;
          if (row < minY) minY = row;
          if (row > maxY) maxY = row;
        }
      }
      if (trackBbox) {
        col++;
        if (col === w) {
          col = 0;
          row++;
        }
      }
    }
    pos = endPos;
  }

  if (maxX < 0) {
    minX = 0;
    minY = 0;
  }
  return { depth: out, validCount, ok: true, minX, minY, maxX, maxY };
}

/**
 * Decode an RVL-compressed depth buffer into a `Uint16Array(numPixels)`.
 * Reuses `outU16` when provided and large enough. Bit-exact with `protocol/_fast_rvl.c`.
 *
 * @param {Uint8Array|ArrayBuffer} bytes
 * @param {number} numPixels
 * @param {Uint16Array|null} [outU16]
 * @returns {Uint16Array}
 */
export function decompressRvl(bytes, numPixels, outU16 = null) {
  return decompressRvlWithStats(bytes, numPixels, outU16, 0).depth;
}

/**
 * Encode a `Uint16Array` depth grid using Andrew Wilson RVL (bit-exact with
 * `protocol/_fast_rvl.c` and `protocol/rvl.py`). Useful for JS tests and round-trip checks.
 *
 * @param {Uint16Array} depthU16
 * @returns {Uint8Array}
 */
export function compressRvl(depthU16) {
  const n = depthU16 ? depthU16.length : 0;
  if (n <= 0) return new Uint8Array(0);
  // Worst case is ~3 bytes/pixel; allocate generous word buffer and slice at end.
  let capWords = Math.max(16, n);
  let words = new Uint32Array(capWords);
  let wordIdx = 0;
  let word = 0;
  let nibbles = 0;

  const ensureCap = () => {
    if (wordIdx + 4 >= capWords) {
      capWords *= 2;
      const next = new Uint32Array(capWords);
      next.set(words);
      words = next;
    }
  };

  const encodeVle = (val) => {
    let v = val >>> 0;
    do {
      let nibble = v & 0x7;
      v >>>= 3;
      if (v !== 0) nibble |= 0x8;
      word = ((word << 4) | nibble) >>> 0;
      if (++nibbles === 8) {
        ensureCap();
        words[wordIdx++] = word;
        nibbles = 0;
        word = 0;
      }
    } while (v !== 0);
  };

  let i = 0;
  let previous = 0;
  while (i < n) {
    let zeros = 0;
    while (i < n && depthU16[i] === 0) {
      i++;
      zeros++;
    }
    encodeVle(zeros);

    const start = i;
    let nonzeros = 0;
    while (i < n && depthU16[i] !== 0) {
      i++;
      nonzeros++;
    }
    encodeVle(nonzeros);

    for (let j = start; j < start + nonzeros; j++) {
      const current = depthU16[j] | 0;
      const delta = current - previous;
      const zz = ((delta << 1) ^ (delta >> 31)) >>> 0;
      encodeVle(zz);
      previous = current;
    }
  }
  if (nibbles > 0) {
    ensureCap();
    words[wordIdx++] = (word << (4 * (8 - nibbles))) >>> 0;
  }
  return new Uint8Array(words.buffer, 0, wordIdx * 4).slice();
}
