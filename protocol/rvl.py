"""
RVL — Fast Lossless Depth Image Compression.

Faithful Python port of Andrew Wilson's reference C codec
("Fast Lossless Depth Image Compression", ISS 2017, Microsoft Research):
https://www.microsoft.com/en-us/research/uploads/prod/2018/09/p100-wilson.pdf

RVL is the depth-stream codec each capture node uses before sending frames
over the LAN: it is lossless on 16-bit depth, tiny, and fast on any CPU
(x86 or ARM/Jetson). It exploits the long runs of zeros that masked depth
images contain (everything outside the human is 0), plus small deltas between
adjacent valid-depth pixels.

Two implementations live here, producing **bit-identical** output:
  * `_compress_py` / `_decompress_py` — pure-stdlib reference (no deps; works
    on the Nano's Python 3.6 and anywhere numpy is missing). Per-pixel Python
    loops → ~1 fps on a weak CPU.
  * `_compress_np` / `_decompress_np` — vectorized NumPy. This is the M0
    real-time path: the per-pixel arithmetic and the VLE nibble packing are
    done with array ops, leaving only a short per-*segment* loop on decode.

The public `compress` / `decompress` dispatch to NumPy when it is importable
and fall back to the pure-Python reference otherwise. The two are exercised
against each other in `tests/test_rvl.py`.

Public API:
    compress(depth: Sequence[int]) -> bytes
    decompress(data: bytes, num_pixels: int) -> array('H')

`depth` is row-major unsigned 16-bit depth (0 = invalid/background).
"""

from array import array
import ctypes
import hashlib
import os
import platform
import shutil
import struct
import subprocess
import tempfile
import threading

try:
    import numpy as _np
except ImportError:                                   # keep the spine dep-free
    _np = None

# Optional C fast-path (`protocol/_fast_rvl.c`): compiled once on demand into
# a content-hashed cache (~/.cache/crypt-capture or /tmp) and loaded via
# ctypes.CDLL (which releases the GIL for the entire call). 100% silent
# fallback to Numba/NumPy/Python when gcc is absent or disabled.
_FAST_LIB = None
_FAST_LIB_TRIED = False
_FAST_LIB_LOCK = threading.Lock()


def _cache_dir():
    home = os.path.expanduser("~")
    if home and home != "~":
        cand = os.path.join(home, ".cache", "crypt-capture")
        try:
            if not os.path.isdir(cand):
                os.makedirs(cand)
            if os.access(cand, os.W_OK):
                return cand
        except OSError:
            pass
    return tempfile.gettempdir()


def _load_fast_lib():
    global _FAST_LIB, _FAST_LIB_TRIED
    if _FAST_LIB_TRIED:
        return _FAST_LIB
    with _FAST_LIB_LOCK:
        if _FAST_LIB_TRIED:
            return _FAST_LIB
        _FAST_LIB_TRIED = True
        if os.environ.get("CRYPT_NO_C_FASTPATH") == "1":
            return None
        src = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "_fast_rvl.c")
        if not os.path.isfile(src):
            return None
        try:
            with open(src, "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()[:12]
        except OSError:
            return None
        arch = platform.machine() or "unknown"
        so_path = os.path.join(
            _cache_dir(), "fast_rvl_%s_%s.so" % (arch, digest))
        if not os.path.isfile(so_path):
            cc = shutil.which("gcc") or shutil.which("cc")
            if not cc:
                return None
            tmp_so = "%s.%d.%d.tmp" % (
                so_path, os.getpid(), threading.get_ident())
            try:
                proc = subprocess.run(
                    [cc, "-O3", "-shared", "-fPIC", src, "-o", tmp_so],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                if proc.returncode != 0 or not os.path.isfile(tmp_so):
                    try:
                        os.remove(tmp_so)
                    except OSError:
                        pass
                    return None
                os.replace(tmp_so, so_path)
            except Exception:
                try:
                    os.remove(tmp_so)
                except OSError:
                    pass
                return None
        try:
            lib = ctypes.CDLL(so_path)
            lib.rvl_compress_c.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
            lib.rvl_compress_c.restype = ctypes.c_int
            lib.rvl_decompress_c.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
            lib.rvl_decompress_c.restype = ctypes.c_int
            lib.fused_mask_c.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
            lib.fused_mask_c.restype = ctypes.c_int
            lib.bleed_mean_fill_c.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p]
            lib.bleed_mean_fill_c.restype = ctypes.c_int
            _FAST_LIB = lib
        except Exception:
            _FAST_LIB = None
        return _FAST_LIB


def get_fast_lib():
    """Return the compiled C fast-path CDLL, or None if unavailable."""
    return _load_fast_lib()


def has_c_fastpath():
    """True when both NumPy and the compiled C fast-path are active."""
    return _np is not None and _load_fast_lib() is not None

# Optional Numba JIT for the DECODE hot path on the relay. RVL decode is
# inherently SEQUENTIAL (variable-length bit codes — a pointer chase the NumPy
# path can't fully vectorize), which is exactly where a JIT-compiled scalar loop
# beats NumPy: near-C speed with no build step. Import-guarded like NumPy, so a
# box without numba just uses the NumPy path (both bit-identical to the
# reference). The node's ENCODE path is left on NumPy (it's already fast enough
# on the Jetson, and numba on ARM is heavier to install).
try:
    from numba import njit as _njit
    _HAVE_NUMBA = True
except ImportError:
    _HAVE_NUMBA = False

_U32 = 0xFFFFFFFF


# ---------------------------------------------------------------------------
# Pure-Python reference (no numpy) — also the spec the numpy path must match.
# ---------------------------------------------------------------------------

class _Writer:
    __slots__ = ("words", "word", "nibbles")

    def __init__(self):
        self.words = []
        self.word = 0
        self.nibbles = 0

    def encode_vle(self, value):
        # Variable-length encoding: 3 data bits + 1 continuation bit per nibble.
        while True:
            nibble = value & 0x7
            value >>= 3
            if value:
                nibble |= 0x8
            self.word = ((self.word << 4) | nibble) & _U32
            self.nibbles += 1
            if self.nibbles == 8:
                self.words.append(self.word)
                self.nibbles = 0
                self.word = 0
            if not value:
                break

    def finish(self):
        if self.nibbles:
            self.words.append((self.word << (4 * (8 - self.nibbles))) & _U32)
        return self.words


class _Reader:
    __slots__ = ("words", "idx", "word", "nibbles")

    def __init__(self, words):
        self.words = words
        self.idx = 0
        self.word = 0
        self.nibbles = 0

    def decode_vle(self):
        value = 0
        bits = 29
        while True:
            if self.nibbles == 0:
                self.word = self.words[self.idx]
                self.idx += 1
                self.nibbles = 8
            nibble = self.word & 0xF0000000
            shifted = (nibble << 1) & _U32
            value |= shifted >> bits if bits >= 0 else shifted << (-bits)
            self.word = (self.word << 4) & _U32
            self.nibbles -= 1
            bits -= 3
            if not (nibble & 0x80000000):
                break
        return value


def _zigzag(delta):
    # Map signed delta to an unsigned value (small magnitudes -> small codes).
    return ((delta << 1) ^ (delta >> 31)) & _U32


def _unzigzag(positive):
    return (positive >> 1) ^ -(positive & 1)


def _compress_py(depth):
    """Compress a row-major unsigned-16-bit depth sequence to RVL bytes."""
    w = _Writer()
    n = len(depth)
    i = 0
    previous = 0
    while i < n:
        zeros = 0
        while i < n and depth[i] == 0:
            i += 1
            zeros += 1
        w.encode_vle(zeros)

        start = i
        nonzeros = 0
        while i < n and depth[i] != 0:
            i += 1
            nonzeros += 1
        w.encode_vle(nonzeros)

        for j in range(start, start + nonzeros):
            current = depth[j]
            delta = current - previous
            w.encode_vle(_zigzag(delta))
            previous = current

    words = w.finish()
    return struct.pack("<%dI" % len(words), *words)


def _decompress_py(data, num_pixels):
    """Inverse of compress(); returns an array('H') of length num_pixels."""
    words = list(struct.unpack("<%dI" % (len(data) // 4), data))
    r = _Reader(words)
    out = array("H", bytes(2 * num_pixels))
    pos = 0
    previous = 0
    remaining = num_pixels
    while remaining > 0:
        zeros = r.decode_vle()
        remaining -= zeros
        for _ in range(zeros):
            out[pos] = 0
            pos += 1
        nonzeros = r.decode_vle()
        remaining -= nonzeros
        for _ in range(nonzeros):
            current = (previous + _unzigzag(r.decode_vle())) & 0xFFFF
            out[pos] = current
            pos += 1
            previous = current
    return out


# ---------------------------------------------------------------------------
# Vectorized NumPy path (M0). Bit-identical to the reference above.
# ---------------------------------------------------------------------------

def _vle_pack(vals):
    """VLE-encode an array of non-negative ints and bit-pack to RVL bytes.

    Mirrors `_Writer`: each value -> nibbles of 3 data bits (LSB group first)
    with a continuation bit on all but the last; nibbles packed 8/word with the
    first nibble in the most-significant position; words little-endian.
    """
    v = _np.asarray(vals, dtype=_np.uint64).ravel()
    if v.size == 0:
        return b""

    # Nibbles per value = max(1, ceil(bitlen/3)); bounded (<=11 for 32-bit vals).
    counts = _np.ones(v.size, dtype=_np.int64)
    tmp = v >> _np.uint64(3)
    while tmp.any():
        counts += tmp > 0
        tmp >>= _np.uint64(3)
    maxnib = int(counts.max())

    k = _np.arange(maxnib, dtype=_np.uint64)                  # nibble index
    data = (v[:, None] >> (_np.uint64(3) * k)[None, :]) & _np.uint64(0x7)
    cont = (k[None, :] < (counts[:, None] - 1)) * _np.uint64(0x8)
    nib = (data | cont).astype(_np.uint8)
    valid = k[None, :] < counts[:, None]
    stream = nib[valid]                                       # row-major = order

    pad = (-stream.size) % 8
    if pad:
        stream = _np.concatenate([stream, _np.zeros(pad, _np.uint8)])
    grp = stream.reshape(-1, 8).astype(_np.uint32)
    sh = (4 * (7 - _np.arange(8))).astype(_np.uint32)        # [28,24,...,0]
    words = _np.bitwise_or.reduce(grp << sh[None, :], axis=1)
    return words.astype("<u4").tobytes()


def _compress_np(depth):
    d = _np.ascontiguousarray(depth).astype(_np.uint16, copy=False).ravel()
    n = d.size
    if n == 0:
        return b""

    mask = d != 0
    # Run-length structure of the mask (alternating zero / nonzero runs).
    starts = _np.concatenate(([0], _np.flatnonzero(mask[1:] != mask[:-1]) + 1))
    lengths = _np.diff(_np.concatenate((starts, [n]))).astype(_np.int64)
    run_nz = mask[starts]
    if run_nz[0]:                              # stream always starts with zeros
        lengths = _np.concatenate(([0], lengths))
    if lengths.size & 1:                       # pair as (zeros, nonzeros)
        lengths = _np.concatenate((lengths, [0]))
    Z = lengths[0::2]
    NZ = lengths[1::2]
    S = Z.size

    # Zigzag deltas across all nonzero pixels in order (previous starts at 0).
    nz_vals = d[mask].astype(_np.int64)
    n_nz = nz_vals.size
    deltas = nz_vals.copy()
    if n_nz:
        deltas[1:] -= nz_vals[:-1]
    zz = ((deltas << 1) ^ (deltas >> 63)) & _U32

    # Value stream per segment: [Z_k, NZ_k, zz of segment k...].
    total = 2 * S + n_nz
    vals = _np.empty(total, dtype=_np.uint64)
    bstart = _np.zeros(S, dtype=_np.int64)
    _np.cumsum((2 + NZ)[:-1], out=bstart[1:])
    vals[bstart] = Z
    vals[bstart + 1] = NZ
    if n_nz:
        seg = _np.repeat(_np.arange(S), NZ)
        cum_nz = _np.zeros(S, dtype=_np.int64)
        _np.cumsum(NZ[:-1], out=cum_nz[1:])
        local = _np.arange(n_nz) - cum_nz[seg]
        vals[bstart[seg] + 2 + local] = zz
    return _vle_pack(vals)


def _vle_unpack(data):
    """Inverse of `_vle_pack`: RVL bytes -> uint64 array of decoded values."""
    words = _np.frombuffer(data, dtype="<u4")
    if words.size == 0:
        return _np.empty(0, dtype=_np.uint64)
    sh = (4 * (7 - _np.arange(8))).astype(_np.uint32)
    nibs = ((words[:, None] >> sh[None, :]) & _np.uint32(0xF)).astype(_np.uint8).ravel()
    bits = (nibs & 0x7).astype(_np.uint64)
    ends = (nibs & 0x8) == 0                  # last nibble of each value
    value_id = _np.cumsum(ends) - ends        # 0-based value index per nibble
    nvals = int(value_id[-1]) + 1
    # Local nibble position within its value -> bit shift (3 bits per nibble).
    counts = _np.bincount(value_id, minlength=nvals)
    vstart = _np.zeros(nvals, dtype=_np.int64)
    _np.cumsum(counts[:-1], out=vstart[1:])
    local = _np.arange(nibs.size, dtype=_np.int64) - vstart[value_id]
    contrib = bits << (_np.uint64(3) * local.astype(_np.uint64))
    # contrib values fit well under 2**53, so float64 bincount is exact.
    return _np.bincount(value_id, weights=contrib.astype(_np.float64),
                        minlength=nvals).astype(_np.uint64)


def _decompress_np(data, num_pixels):
    out = _np.zeros(num_pixels, dtype=_np.uint16)
    if num_pixels == 0:
        return array("H", out.tobytes())
    vals = _vle_unpack(data)

    # Parse (zeros, nonzeros) segment headers. The recurrence is data-dependent
    # (a pointer chase), so this short loop runs once per *segment*, not pixel;
    # masked depth has long runs => few segments. Trailing zero-padding values
    # are ignored because we stop at num_pixels.
    Zs, NZs = [], []
    p = pixels = 0
    while pixels < num_pixels:
        z = int(vals[p]); nz = int(vals[p + 1])
        Zs.append(z); NZs.append(nz)
        pixels += z + nz
        p += 2 + nz
    Z = _np.array(Zs, dtype=_np.int64)
    NZ = _np.array(NZs, dtype=_np.int64)
    S = Z.size
    n_nz = int(NZ.sum())
    if n_nz == 0:
        return array("H", out.tobytes())

    bstart = _np.zeros(S, dtype=_np.int64)
    _np.cumsum((2 + NZ)[:-1], out=bstart[1:])
    cum_nz = _np.zeros(S, dtype=_np.int64)
    _np.cumsum(NZ[:-1], out=cum_nz[1:])
    seg = _np.repeat(_np.arange(S), NZ)
    local = _np.arange(n_nz) - cum_nz[seg]

    zz = vals[bstart[seg] + 2 + local]
    dd = (zz >> _np.uint64(1)).astype(_np.int64) ^ -(zz & _np.uint64(1)).astype(_np.int64)
    nz_vals = (_np.cumsum(dd) & 0xFFFF).astype(_np.uint16)   # running depth

    pix_start = _np.zeros(S, dtype=_np.int64)
    _np.cumsum((Z + NZ)[:-1], out=pix_start[1:])
    out[(pix_start + Z)[seg] + local] = nz_vals
    return array("H", out.tobytes())


# ---------------------------------------------------------------------------
# Numba-JIT decode (relay hot path). One tight sequential pass — the same
# algorithm as `_decompress_py`, compiled to near-C. Bit-identical to both
# other paths (cross-checked in tests/test_rvl.py).
# ---------------------------------------------------------------------------

if _HAVE_NUMBA:

    @_njit(cache=True)
    def _decode_vle_nb(words, idx, word, nibbles):
        # Mirrors _Reader.decode_vle. uint32 wraparound in numba == the
        # reference's `& _U32` masks; `value` is uint64 (fits any RVL value).
        value = _np.uint64(0)
        bits = 29
        while True:
            if nibbles == 0:
                word = words[idx]
                idx += 1
                nibbles = 8
            nibble = word & _np.uint32(0xF0000000)
            # Explicit uint32() casts force the 32-bit wrap the reference gets
            # via `& _U32` — numba widens `uint32 << n` to a signed 64-bit type,
            # which would otherwise leak high bits into the next nibble read.
            shifted = _np.uint32(nibble << _np.uint32(1))
            if bits >= 0:
                value |= _np.uint64(shifted) >> _np.uint64(bits)
            else:
                value |= _np.uint64(shifted) << _np.uint64(-bits)
            word = _np.uint32(word << _np.uint32(4))
            nibbles -= 1
            bits -= 3
            if (nibble & _np.uint32(0x80000000)) == 0:
                break
        return value, idx, word, nibbles

    @_njit(nogil=True, cache=True)
    def _encode_vle_nb(val, out, out_idx, word, nibbles):
        v = _np.uint32(val)
        while True:
            nibble = v & _np.uint32(0x7)
            v = v >> _np.uint32(3)
            if v != _np.uint32(0):
                nibble = nibble | _np.uint32(0x8)
            word = _np.uint32((word << _np.uint32(4)) | nibble)
            nibbles += 1
            if nibbles == 8:
                out[out_idx] = word
                out_idx += 1
                nibbles = 0
                word = _np.uint32(0)
            if v == _np.uint32(0):
                break
        return out_idx, word, nibbles

    @_njit(nogil=True, cache=True)
    def _compress_numba_u32(depth):
        n = depth.size
        out = _np.empty(n + 16, dtype=_np.uint32)
        out_idx = 0
        word = _np.uint32(0)
        nibbles = 0
        i = 0
        previous = _np.int32(0)
        while i < n:
            zeros = _np.uint32(0)
            while i < n and depth[i] == 0:
                i += 1
                zeros += _np.uint32(1)
            out_idx, word, nibbles = _encode_vle_nb(
                zeros, out, out_idx, word, nibbles)
            start = i
            nonzeros = _np.uint32(0)
            while i < n and depth[i] != 0:
                i += 1
                nonzeros += _np.uint32(1)
            out_idx, word, nibbles = _encode_vle_nb(
                nonzeros, out, out_idx, word, nibbles)
            for j in range(start, start + int(nonzeros)):
                cur = _np.int32(depth[j])
                delta = cur - previous
                zz = _np.uint32(
                    (delta << _np.int32(1)) ^ (delta >> _np.int32(31)))
                out_idx, word, nibbles = _encode_vle_nb(
                    zz, out, out_idx, word, nibbles)
                previous = cur
        if nibbles > 0:
            out[out_idx] = _np.uint32(word << _np.uint32(4 * (8 - nibbles)))
            out_idx += 1
        return out[:out_idx]

    def _compress_numba(depth):
        d = _np.ascontiguousarray(depth, dtype=_np.uint16).ravel()
        if d.size == 0:
            return b""
        return _compress_numba_u32(d).tobytes()

    @_njit(nogil=True, cache=True)
    def _decompress_numba(words, num_pixels):
        out = _np.zeros(num_pixels, dtype=_np.uint16)
        idx = 0
        word = _np.uint32(0)
        nibbles = 0
        pos = 0
        previous = _np.int64(0)
        while pos < num_pixels:
            zeros, idx, word, nibbles = _decode_vle_nb(words, idx, word, nibbles)
            for _z in range(_np.int64(zeros)):
                if pos >= num_pixels:                    # guard malformed streams
                    break
                pos += 1                                 # out already zero-filled
            nonzeros, idx, word, nibbles = _decode_vle_nb(words, idx, word, nibbles)
            for _n in range(_np.int64(nonzeros)):
                if pos >= num_pixels:
                    break
                zz, idx, word, nibbles = _decode_vle_nb(words, idx, word, nibbles)
                delta = _np.int64(zz >> _np.uint64(1)) ^ -_np.int64(zz & _np.uint64(1))
                previous = (previous + delta) & 0xFFFF
                out[pos] = _np.uint16(previous)
                pos += 1
        return out


# ---------------------------------------------------------------------------
# C fast-path (ctypes, releases GIL). Bit-identical to reference & NumPy.
# ---------------------------------------------------------------------------

def _compress_c(depth):
    lib = _load_fast_lib()
    if lib is None or _np is None:
        return None
    d = _np.ascontiguousarray(depth, dtype=_np.uint16).ravel()
    n = int(d.size)
    if n == 0:
        return b""
    out = _np.empty(max(64, n * 4 + 16), dtype=_np.uint8)
    sz = lib.rvl_compress_c(d.ctypes.data, n, out.ctypes.data)
    if sz <= 0:
        return b""
    return out[:sz].tobytes()


def _decompress_c_into(data, out_u16):
    lib = _load_fast_lib()
    if lib is None or _np is None:
        return False
    n = int(out_u16.size)
    if n == 0:
        return True
    src = _np.frombuffer(data, dtype=_np.uint8)
    rc = lib.rvl_decompress_c(
        src.ctypes.data, int(src.size), out_u16.ctypes.data, n)
    return rc >= 0


# ---------------------------------------------------------------------------
# Public dispatch: C fast-path -> Numba (decode) -> NumPy -> pure Python.
# ---------------------------------------------------------------------------

def encoder_name():
    """Which compress() implementation THIS process will use ('c', 'numba',
    'numpy' or 'python')."""
    if has_c_fastpath():
        return "c"
    if _HAVE_NUMBA and _np is not None:
        return "numba"
    if _np is not None:
        return "numpy"
    return "python"


def compress(depth):
    """Compress a row-major unsigned-16-bit depth sequence to RVL bytes."""
    if has_c_fastpath():
        res = _compress_c(depth)
        if res is not None:
            return res
    if _HAVE_NUMBA and _np is not None:
        return _compress_numba(depth)
    if _np is not None:
        return _compress_np(depth)
    return _compress_py(depth)


def decoder_name():
    """Which decompress() implementation THIS process will use ('c', 'numba',
    'numpy' or 'python') — for the relay's startup log."""
    if has_c_fastpath():
        return "c"
    if _HAVE_NUMBA and _np is not None:
        return "numba"
    if _np is not None:
        return "numpy"
    return "python"


def decompress_into(data, out_u16):
    """Decode RVL bytes directly into a contiguous uint16 NumPy array `out_u16`
    with zero intermediate array/bytes copies on the C fast-path (releases GIL).
    Returns `out_u16`. Works with 1-D or 2-D contiguous uint16 arrays."""
    if _np is None:
        raise RuntimeError("decompress_into requires numpy")
    if out_u16.dtype != _np.uint16 or not out_u16.flags.c_contiguous:
        raise ValueError("out_u16 must be a C-contiguous uint16 numpy array")
    n = int(out_u16.size)
    if n == 0:
        return out_u16
    if has_c_fastpath() and _decompress_c_into(data, out_u16):
        return out_u16
    if _HAVE_NUMBA:
        words = _np.frombuffer(data, dtype=_np.uint32)
        out_u16.ravel()[:] = _decompress_numba(words, n)
        return out_u16
    dec = _decompress_np(data, n)
    out_u16.ravel()[:] = _np.frombuffer(dec, dtype=_np.uint16)
    return out_u16


def decompress(data, num_pixels):
    """Inverse of compress(); returns an array('H') of length num_pixels.

    Prefers the C fast-path (GIL-releasing near-C decode), else Numba JIT,
    else vectorized NumPy, else pure-Python reference — all bit-identical."""
    if num_pixels == 0:
        return array("H")
    if has_c_fastpath():
        out = _np.empty(num_pixels, dtype=_np.uint16)
        if _decompress_c_into(data, out):
            return array("H", out.tobytes())
    if _HAVE_NUMBA and _np is not None:
        words = _np.frombuffer(data, dtype=_np.uint32)
        return array("H", _decompress_numba(words, num_pixels).tobytes())
    if _np is not None:
        return _decompress_np(data, num_pixels)
    return _decompress_py(data, num_pixels)
