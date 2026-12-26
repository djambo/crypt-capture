"""
Binary preview-frame encoders (CPV1, CPV2, CPV3, CPV4) for central -> browser
WebSocket delivery and CPR1/CPR2 recording tees (see docs/preview_protocol.md).
"""

import struct

import numpy as np

PREVIEW_MAGIC = b"CPV1"
PREVIEW_MAGIC_V2 = b"CPV2"                    # compact wire format (--wire cpv2)
PREVIEW_MAGIC_V3 = b"CPV3"                    # GPU-unproject wire (depth + bitmap)
PREVIEW_MAGIC_V4 = b"CPV4"                    # pass-through RVL depth + cropped JPEG

# Concise aliases matching the module namespace.
MAGIC = PREVIEW_MAGIC
MAGIC_V2 = PREVIEW_MAGIC_V2
MAGIC_V3 = PREVIEW_MAGIC_V3
MAGIC_V4 = PREVIEW_MAGIC_V4

_PREVIEW_HEADER = struct.Struct("<4sIIII")   # magic, flags, sensor, frame, count
_CPV2_QUANT = struct.Struct("<ffff")         # offset xyz + uniform scale (metres)

# CPV4 structs (little-endian, 4-byte aligned sections):
#   Header (28B): magic(4s), ver(u16=4), flags(u16), sensor(u32), frame(u32),
#                 count(u32), grid_w(u16), grid_h(u16), step_u(u8), step_v(u8),
#                 reserved(u16=0)
#   Optional Gravity (12B): 3 x f32
#   Descriptors (16B): depth_len(u32), color_len(u32),
#                      color_x0(u16), color_y0(u16), color_bw(u16), color_bh(u16)
#   Optional CTEX header (12B): tex_x0(u16), tex_y0(u16), tex_w(u16), tex_h(u16),
#                               tex_len(u32)
CPV4_VERSION = 4
_CPV4_HEADER = struct.Struct("<4sHHIIIHHBBH")
_CPV4_GRAVITY = struct.Struct("<fff")
_CPV4_DESC = struct.Struct("<IIHHHH")
_CPV4_CTEX = struct.Struct("<HHHHI")

CPV4_FLAG_HAS_RGB = 0x01
CPV4_FLAG_HAS_GRAVITY = 0x02
CPV4_FLAG_COLOR_JPEG = 0x04
CPV4_FLAG_HAS_TEXTURE = 0x08
CPV4_FLAG_IR_GRAY = 0x10
CPV4_FLAG_DEPTH_RVL = 0x20
CPV4_FLAG_TEXTURE_SYNCED = 0x40               # CTEX frame_id == depth frame_id (0 ms lag)

_PAD4 = (b"", b"\x00", b"\x00\x00", b"\x00\x00\x00")


def pad4(n):
    """Number of zero padding bytes (0..3) to align `n` to a 4-byte boundary."""
    return (4 - (n & 3)) & 3

FLAG_POSITIONS = 0x1
FLAG_RGB = 0x2
FLAG_GRAVITY = 0x4                            # trailing 3x float32 gravity (down) vec
FLAG_GRID = 0x8                               # trailing depth-grid index/bitmap block
FLAG_UV = 0x10                                # trailing count x 2 uint16 texture UVs
FLAG_TEXTURE = 0x20                           # trailing JPEG colour image (last block)

# Per-frame bounding-box uint16 scale gives quantum = span/65535 (~0.03 mm for a
# 2 m subject, ~0.12 mm for an 8 m room), well below Azure Kinect ToF noise.
CPV2_QUANT_LEVELS = 65535.0


def _quantize_positions(xyz):
    """CPV2 positions: metres float32 -> uint16 with a per-frame offset (the
    min corner) and a single uniform scale (isotropic step = max_span/65535).
    Returns (offset f32[3], scale f32, q uint16[n,3]). Dequantise in the viewer
    as q*scale + offset. Empty / zero-span frames get scale=1."""
    n = int(xyz.shape[0])
    if n == 0:
        return (np.zeros(3, dtype=np.float32), np.float32(1.0),
                np.empty((0, 3), dtype=np.uint16))
    lo = xyz.min(axis=0)
    span = float((xyz.max(axis=0) - lo).max())
    scale = span / CPV2_QUANT_LEVELS if span > 0.0 else 1.0
    q = np.round((xyz - lo) / scale)
    np.clip(q, 0.0, CPV2_QUANT_LEVELS, out=q)
    return lo.astype(np.float32), np.float32(scale), q.astype(np.uint16)


def _uv_block(uv):
    """Serialise the texture-UV block: count x 2 uint16, normalised [0,1]*65535."""
    q = np.clip(np.asarray(uv, dtype=np.float32), 0.0, 1.0) * 65535.0
    return np.ascontiguousarray(np.rint(q), dtype="<u2").tobytes()


def _texture_block(texture):
    """Serialise the texture block (LAST): u8 format, u16 w, u16 h, u32 len,
    then a normalised crop rect (u0,v0,u1,v1 f32 in [0,1] of the full colour
    image the JPEG was cropped from), then the encoded image bytes.
    `texture` = dict(format, width, height, data[, crop]). (0,0,1,1) = full."""
    data = texture["data"]
    crop = texture.get("crop")
    u0, v0, u1, v1 = (0.0, 0.0, 1.0, 1.0) if crop is None else crop
    return (struct.pack("<BHHIffff", int(texture.get("format", 0)) & 0xFF,
                        int(texture["width"]) & 0xFFFF,
                        int(texture["height"]) & 0xFFFF, len(data),
                        float(u0), float(v0), float(u1), float(v1)) + data)


def build_message(sensor_id, frame_id, xyz, rgb=None, gravity=None, grid=None,
                  fmt="cpv1", uv=None, texture=None):
    """Serialise one point-cloud frame in 'cpv1' (float32 positions + u32 grid
    indices) or 'cpv2' (uint16 quantised positions + valid-mask bitmap grid).
    Flag bits are identical between formats; the 4-byte magic selects layout."""
    count = int(xyz.shape[0])
    flags = (FLAG_POSITIONS
             | (FLAG_RGB if rgb is not None else 0)
             | (FLAG_GRAVITY if gravity is not None else 0)
             | (FLAG_GRID if grid is not None else 0)
             | (FLAG_UV if uv is not None else 0)
             | (FLAG_TEXTURE if texture is not None else 0))
    if fmt == "cpv2":
        return _build_message_v2(sensor_id, frame_id, count, flags, xyz, rgb,
                                 gravity, grid, uv, texture)
    header = _PREVIEW_HEADER.pack(
        PREVIEW_MAGIC, flags, sensor_id & 0xFFFFFFFF,
        frame_id & 0xFFFFFFFF, count)
    # Collect blocks and join once to avoid O(n^2) buffer reallocations.
    parts = [header, np.ascontiguousarray(xyz, dtype="<f4").tobytes()]
    if rgb is not None:
        parts.append(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
    if gravity is not None:
        parts.append(np.asarray(gravity, dtype="<f4").tobytes())
    if grid is not None:
        grid_w, grid_h, indices = grid
        parts.append(struct.pack("<HH", grid_w & 0xFFFF, grid_h & 0xFFFF))
        parts.append(np.ascontiguousarray(indices, dtype="<u4").tobytes())
    if uv is not None:
        parts.append(_uv_block(uv))
    if texture is not None:
        parts.append(_texture_block(texture))
    return b"".join(parts)


def _build_message_v2(sensor_id, frame_id, count, flags, xyz, rgb, gravity,
                      grid, uv=None, texture=None):
    """CPV2 payload: 20-byte header (magic CPV2), 16-byte quant block (offset
    xyz f32 + uniform scale f32), uint16 positions, optional rgb, optional
    gravity (f32), optional LSB-first valid-mask bitmap grid, and optional
    UV/texture blocks (byte-identical to CPV1)."""
    offset, scale, q = _quantize_positions(xyz)
    header = _PREVIEW_HEADER.pack(
        PREVIEW_MAGIC_V2, flags, sensor_id & 0xFFFFFFFF,
        frame_id & 0xFFFFFFFF, count)
    parts = [header,
             _CPV2_QUANT.pack(float(offset[0]), float(offset[1]),
                              float(offset[2]), float(scale)),
             np.ascontiguousarray(q, dtype="<u2").tobytes()]
    if rgb is not None:
        parts.append(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
    if gravity is not None:
        parts.append(np.asarray(gravity, dtype="<f4").tobytes())
    if grid is not None:
        grid_w, grid_h, indices = grid
        mask = np.zeros(grid_w * grid_h, dtype=np.uint8)
        mask[indices] = 1
        packed = np.packbits(mask, bitorder="little")
        parts.append(struct.pack("<HH", grid_w & 0xFFFF, grid_h & 0xFFFF))
        parts.append(packed.tobytes())
    if uv is not None:
        parts.append(_uv_block(uv))
    if texture is not None:
        parts.append(_texture_block(texture))
    return b"".join(parts)


def build_message_v3(sensor_id, frame_id, depth_vals, grid_w, grid_h, indices,
                     step_u, step_v, gravity=None, texture=None, rgb=None,
                     mask=None):
    """CPV3 payload: the browser unprojects on the GPU (docs/preview_protocol.md).
    20-byte header (magic CPV3), 4-byte step block (u16 step_u, step_v),
    valid-pixel depth (count x uint16 mm, row-major), optional per-point RGB
    (count x u8 x 3), optional pre-rig view-frame gravity (3 x f32; browser
    applies rig), LSB-first valid-mask bitmap grid, and optional texture block
    (with 16-byte crop rect, for the mesh render).

    When `mask` (a `(grid_h, grid_w)` boolean/uint8 valid mask) is supplied,
    `np.packbits` packs it directly instead of allocating a temporary buffer
    and scattering `indices`. `rgb` may be a uint8 ndarray or pre-packed bytes."""
    count = int(len(depth_vals))
    flags = (FLAG_POSITIONS | FLAG_GRID
             | (FLAG_RGB if rgb is not None else 0)
             | (FLAG_GRAVITY if gravity is not None else 0)
             | (FLAG_TEXTURE if texture is not None else 0))
    header = _PREVIEW_HEADER.pack(
        PREVIEW_MAGIC_V3, flags, sensor_id & 0xFFFFFFFF,
        frame_id & 0xFFFFFFFF, count)
    parts = [
        header,
        struct.pack("<HH", int(step_u) & 0xFFFF, int(step_v) & 0xFFFF),
        np.ascontiguousarray(depth_vals, dtype="<u2").tobytes(),
    ]
    if rgb is not None:
        if isinstance(rgb, (bytes, bytearray, memoryview)):
            parts.append(rgb)
        else:
            parts.append(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
    if gravity is not None:
        parts.append(np.asarray(gravity, dtype="<f4").tobytes())
    if mask is not None:
        m_arr = mask if mask.flags.c_contiguous else np.ascontiguousarray(mask)
        packed = np.packbits(m_arr.ravel(), bitorder="little")
    else:
        m_buf = np.zeros(grid_w * grid_h, dtype=np.uint8)
        m_buf[indices] = 1
        packed = np.packbits(m_buf, bitorder="little")
    parts.append(struct.pack("<HH", grid_w & 0xFFFF, grid_h & 0xFFFF))
    parts.append(packed.tobytes())
    if texture is not None:
        parts.append(_texture_block(texture))
    return b"".join(parts)


def _ctex_pixel_rect(texture, color_calib=None):
    """Convert a node CTEX dict `{width, height, crop=(u0,v0,u1,v1), data}`
    into full colour image pixel coordinates `(tex_x0, tex_y0, tex_w, tex_h)`
    for CPV4's `<HHHHI>` CTEX header."""
    crop = texture.get("crop")
    if color_calib is not None and color_calib.get("width") and color_calib.get("height"):
        full_w = int(color_calib["width"])
        full_h = int(color_calib["height"])
    else:
        full_w = int(texture.get("width", 0))
        full_h = int(texture.get("height", 0))
    if crop is None or tuple(crop) == (0.0, 0.0, 1.0, 1.0):
        return 0, 0, full_w & 0xFFFF, full_h & 0xFFFF
    u0, v0, u1, v1 = crop
    x0 = max(0, min(full_w, int(round(float(u0) * full_w))))
    y0 = max(0, min(full_h, int(round(float(v0) * full_h))))
    x1 = max(x0, min(full_w, int(round(float(u1) * full_w))))
    y1 = max(y0, min(full_h, int(round(float(v1) * full_h))))
    return x0 & 0xFFFF, y0 & 0xFFFF, (x1 - x0) & 0xFFFF, (y1 - y0) & 0xFFFF


def build_message_v4(sensor_id, frame_id, depth_bytes, grid_w, grid_h,
                     step_u=1, step_v=1, count=0, depth_rvl=True,
                     color_bytes=b"", color_jpeg=False,
                     color_rect=(0, 0, 0, 0), ir_gray=False,
                     gravity=None, texture=None, color_calib=None):
    """CPV4 payload: zero-copy pass-through of RVL (or raw u16) depth +
    cropped JPEG (or raw RGB) color + optional CTEX, with every section
    4-byte aligned so browser TypedArray views require zero alignment copies.

    Layout (little-endian):
      - Header (28B): <4sHHIIIHHBBH> magic="CPV4", ver=4, flags, sensor_id,
        frame_id, count, grid_w, grid_h, step_u, step_v, reserved=0
      - Optional Gravity (12B if CPV4_FLAG_HAS_GRAVITY): <3f>
      - Payload Descriptors (16B): <IIHHHH> depth_len, color_len,
        color_x0, color_y0, color_bw, color_bh
      - depth_bytes + pad4(depth_len)
      - color_bytes + pad4(color_len) (omitted if color_len == 0)
      - Optional CTEX (if CPV4_FLAG_HAS_TEXTURE):
        <HHHHI> tex_x0, tex_y0, tex_w, tex_h, tex_len + tex_bytes + pad4(tex_len)
    """
    if depth_bytes is None:
        depth_bytes = b""
    if color_bytes is None:
        color_bytes = b""
    dlen = len(depth_bytes)
    clen = len(color_bytes)
    has_rgb = clen > 0
    has_tex = texture is not None and bool(texture.get("data"))
    tex_synced = bool(has_tex and texture.get("synced"))

    flags = (
        (CPV4_FLAG_HAS_RGB if has_rgb else 0)
        | (CPV4_FLAG_HAS_GRAVITY if gravity is not None else 0)
        | (CPV4_FLAG_COLOR_JPEG if (has_rgb and color_jpeg) else 0)
        | (CPV4_FLAG_HAS_TEXTURE if has_tex else 0)
        | (CPV4_FLAG_IR_GRAY if (has_rgb and ir_gray) else 0)
        | (CPV4_FLAG_DEPTH_RVL if depth_rvl else 0)
        | (CPV4_FLAG_TEXTURE_SYNCED if tex_synced else 0)
    )

    cx0, cy0, cbw, cbh = color_rect if (has_rgb and color_jpeg) else (0, 0, 0, 0)
    header = _CPV4_HEADER.pack(
        PREVIEW_MAGIC_V4,
        CPV4_VERSION,
        flags,
        int(sensor_id) & 0xFFFFFFFF,
        int(frame_id) & 0xFFFFFFFF,
        int(count) & 0xFFFFFFFF,
        int(grid_w) & 0xFFFF,
        int(grid_h) & 0xFFFF,
        int(step_u) & 0xFF,
        int(step_v) & 0xFF,
        0,
    )
    parts = [header]
    if gravity is not None:
        parts.append(_CPV4_GRAVITY.pack(
            float(gravity[0]), float(gravity[1]), float(gravity[2])))
    parts.append(_CPV4_DESC.pack(
        dlen, clen,
        int(cx0) & 0xFFFF, int(cy0) & 0xFFFF,
        int(cbw) & 0xFFFF, int(cbh) & 0xFFFF,
    ))
    if dlen:
        parts.append(depth_bytes)
        p = pad4(dlen)
        if p:
            parts.append(_PAD4[p])
    if clen:
        parts.append(color_bytes)
        p = pad4(clen)
        if p:
            parts.append(_PAD4[p])
    if has_tex:
        tdata = texture["data"]
        tlen = len(tdata)
        tx0, ty0, tw, th = _ctex_pixel_rect(texture, color_calib=color_calib)
        parts.append(_CPV4_CTEX.pack(tx0, ty0, tw, th, tlen))
        parts.append(tdata)
        p = pad4(tlen)
        if p:
            parts.append(_PAD4[p])
    return b"".join(parts)
