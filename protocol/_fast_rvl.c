/*
 * Fast C kernels for crypt-capture (node & central relay hot paths).
 *
 * Compiled on demand by protocol/rvl.py via `gcc -O3 -shared -fPIC` into a
 * content-hashed cache under ~/.cache/crypt-capture (or /tmp). Loaded via
 * ctypes.CDLL, which automatically releases the Python GIL for the entire call.
 *
 * Exports:
 *   - rvl_compress_c / rvl_decompress_c: bit-identical Andrew Wilson RVL
 *     (ISS 2017) matching protocol/rvl.py:_compress_py / _decompress_py.
 *   - fused_mask_c: single-pass uint16 plate-threshold foreground mask +
 *     bbox-cropped speckle denoise + bbox-cropped silhouette erosion.
 *   - bleed_mean_fill_c: 2px 4-neighbour RGB edge dilation + mean foreground
 *     fill for bbox-cropped JPEG colour encoding (eliminates black-edge DCT
 *     ringing and shrinks JPEG bytes by ~17-35%).
 *
 * Pure C99, zero external dependencies beyond libc.
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* --- Andrew Wilson RVL (bit-identical to protocol/rvl.py) ---------------- */

static inline void encode_vle(int32_t value, uint32_t **pbuf,
                              uint32_t *word, int *nibbles) {
    uint32_t v = (uint32_t)value;
    do {
        uint32_t nibble = v & 0x7u;
        v >>= 3;
        if (v) {
            nibble |= 0x8u;
        }
        *word = (*word << 4) | nibble;
        if (++(*nibbles) == 8) {
            *(*pbuf)++ = *word;
            *nibbles = 0;
            *word = 0;
        }
    } while (v);
}

static inline int decode_vle_checked(const uint32_t **pbuf,
                                     const uint32_t *end,
                                     uint32_t *word, int *nibbles,
                                     uint32_t *out_val) {
    uint32_t value = 0;
    int bits = 29;
    for (;;) {
        if (*nibbles == 0) {
            if (*pbuf >= end) {
                return 0;
            }
            *word = *(*pbuf)++;
            *nibbles = 8;
        }
        uint32_t nibble = *word & 0xF0000000u;
        uint32_t shifted = nibble << 1;
        if (bits >= 0) {
            value |= shifted >> bits;
        } else {
            value |= shifted << (-bits);
        }
        *word <<= 4;
        (*nibbles)--;
        bits -= 3;
        if (!(nibble & 0x80000000u)) {
            break;
        }
        if (bits < -32) {
            return 0;
        }
    }
    *out_val = value;
    return 1;
}

int rvl_compress_c(const uint16_t *input, int num_pixels, uint8_t *output) {
    if (num_pixels <= 0 || !input || !output) {
        return 0;
    }
    uint32_t *pbuf = (uint32_t *)output;
    uint32_t word = 0;
    int nibbles = 0;
    int i = 0;
    int32_t previous = 0;

    while (i < num_pixels) {
        int zeros = 0;
        while (i < num_pixels && input[i] == 0) {
            i++;
            zeros++;
        }
        encode_vle(zeros, &pbuf, &word, &nibbles);

        int start = i;
        int nonzeros = 0;
        while (i < num_pixels && input[i] != 0) {
            i++;
            nonzeros++;
        }
        encode_vle(nonzeros, &pbuf, &word, &nibbles);

        for (int j = start; j < start + nonzeros; j++) {
            int32_t current = (int32_t)input[j];
            int32_t delta = current - previous;
            int32_t zz = (delta << 1) ^ (delta >> 31);
            encode_vle(zz, &pbuf, &word, &nibbles);
            previous = current;
        }
    }
    if (nibbles) {
        *pbuf++ = word << (4 * (8 - nibbles));
    }
    return (int)((uint8_t *)pbuf - output);
}

int rvl_decompress_c(const uint8_t *input, int input_len,
                     uint16_t *output, int num_pixels) {
    if (num_pixels <= 0) {
        return 0;
    }
    if (!input || !output || input_len < 0) {
        return -1;
    }
    const uint32_t *pbuf = (const uint32_t *)input;
    const uint32_t *end = pbuf + (input_len / 4);
    uint32_t word = 0;
    int nibbles = 0;
    int pos = 0;
    int32_t previous = 0;

    while (pos < num_pixels) {
        uint32_t zeros = 0;
        if (!decode_vle_checked(&pbuf, end, &word, &nibbles, &zeros)) {
            if (pos < num_pixels) {
                memset(output + pos, 0,
                       (size_t)(num_pixels - pos) * sizeof(uint16_t));
            }
            return -1;
        }
        int z = (zeros > (uint32_t)(num_pixels - pos))
                    ? (num_pixels - pos)
                    : (int)zeros;
        if (z > 0) {
            memset(output + pos, 0, (size_t)z * sizeof(uint16_t));
            pos += z;
        }
        if (pos >= num_pixels) {
            break;
        }
        uint32_t nonzeros = 0;
        if (!decode_vle_checked(&pbuf, end, &word, &nibbles, &nonzeros)) {
            if (pos < num_pixels) {
                memset(output + pos, 0,
                       (size_t)(num_pixels - pos) * sizeof(uint16_t));
            }
            return -1;
        }
        int nz = (nonzeros > (uint32_t)(num_pixels - pos))
                     ? (num_pixels - pos)
                     : (int)nonzeros;
        for (int k = 0; k < nz; k++) {
            uint32_t zz = 0;
            if (!decode_vle_checked(&pbuf, end, &word, &nibbles, &zz)) {
                if (pos < num_pixels) {
                    memset(output + pos, 0,
                           (size_t)(num_pixels - pos) * sizeof(uint16_t));
                }
                return -1;
            }
            int32_t delta = (int32_t)(zz >> 1) ^ -(int32_t)(zz & 1u);
            previous = (previous + delta) & 0xFFFF;
            output[pos++] = (uint16_t)previous;
        }
    }
    return pos;
}

/* --- Fused foreground mask + bbox-cropped denoise + bbox-cropped erode --- */
/*
 * plate_thresh: optional (h, w) uint16 array where:
 *   0   -> plate unknown at this pixel (keep any depth > 0)
 *   t>0 -> keep iff depth < t (with t = clamp(ceil(plate - margin), 1, 65535),
 *          which is bit-identical to float32(depth) < plate - margin).
 * out_depth: (h, w) uint16 output (zeroed outside surviving foreground).
 * out_bbox:  optional int32[4] receiving [x0, y0, bw, bh] of surviving pixels.
 * Returns count of surviving valid pixels (or -1 on OOM).
 */
int fused_mask_c(const uint16_t *depth, const uint16_t *plate_thresh,
                 int w, int h, int min_neighbors, int erode_px,
                 uint16_t *out_depth, int *out_bbox) {
    if (!depth || !out_depth || w <= 0 || h <= 0) {
        if (out_bbox) {
            out_bbox[0] = out_bbox[1] = out_bbox[2] = out_bbox[3] = 0;
        }
        return 0;
    }
    size_t n = (size_t)w * (size_t)h;
    uint8_t *m1 = (uint8_t *)calloc(n, 1);
    if (!m1) {
        return -1;
    }
    uint8_t *m2 = NULL;
    if (min_neighbors > 0 || erode_px > 0) {
        m2 = (uint8_t *)calloc(n, 1);
        if (!m2) {
            free(m1);
            return -1;
        }
    }

    int x0 = w, y0 = h, x1 = -1, y1 = -1;
    if (plate_thresh) {
        for (int y = 0; y < h; y++) {
            int row = y * w;
            for (int x = 0; x < w; x++) {
                uint16_t d = depth[row + x];
                if (d == 0) continue;
                uint16_t pt = plate_thresh[row + x];
                if (pt != 0 && d >= pt) continue;
                m1[row + x] = 1;
                if (x < x0) x0 = x;
                if (x > x1) x1 = x;
                if (y < y0) y0 = y;
                if (y > y1) y1 = y;
            }
        }
    } else {
        for (int y = 0; y < h; y++) {
            int row = y * w;
            for (int x = 0; x < w; x++) {
                if (depth[row + x] == 0) continue;
                m1[row + x] = 1;
                if (x < x0) x0 = x;
                if (x > x1) x1 = x;
                if (y < y0) y0 = y;
                if (y > y1) y1 = y;
            }
        }
    }

    if (x1 < x0) {
        memset(out_depth, 0, n * sizeof(uint16_t));
        if (out_bbox) {
            out_bbox[0] = out_bbox[1] = out_bbox[2] = out_bbox[3] = 0;
        }
        free(m1);
        free(m2);
        return 0;
    }

    uint8_t *cur = m1;
    uint8_t *nxt = m2;

    /* Speckle filter: keep pixel iff >= min_neighbors of 8 neighbours kept. */
    if (min_neighbors > 0) {
        for (int y = y0; y <= y1; y++) {
            int y_lo = (y > 0) ? -1 : 0;
            int y_hi = (y + 1 < h) ? 1 : 0;
            for (int x = x0; x <= x1; x++) {
                if (!cur[y * w + x]) {
                    nxt[y * w + x] = 0;
                    continue;
                }
                int x_lo = (x > 0) ? -1 : 0;
                int x_hi = (x + 1 < w) ? 1 : 0;
                int c = 0;
                for (int dy = y_lo; dy <= y_hi; dy++) {
                    const uint8_t *r = cur + (y + dy) * w;
                    for (int dx = x_lo; dx <= x_hi; dx++) {
                        c += r[x + dx];
                    }
                }
                /* Subtract self (which is 1). */
                nxt[y * w + x] = ((c - 1) >= min_neighbors) ? 1 : 0;
            }
        }
        uint8_t *tmp = cur;
        cur = nxt;
        nxt = tmp;
    }

    /* Silhouette-rim erosion: keep pixel iff self and all 8 neighbours kept. */
    for (int ep = 0; ep < erode_px; ep++) {
        /* Clear only the active bbox in nxt before writing eroded survivors. */
        for (int y = y0; y <= y1; y++) {
            memset(nxt + y * w + x0, 0, (size_t)(x1 - x0 + 1));
        }
        int ys = (y0 > 1) ? y0 : 1;
        int ye = (y1 < h - 2) ? y1 : (h - 2);
        int xs = (x0 > 1) ? x0 : 1;
        int xe = (x1 < w - 2) ? x1 : (w - 2);
        for (int y = ys; y <= ye; y++) {
            const uint8_t *rm = cur + (y - 1) * w;
            const uint8_t *r0 = cur + y * w;
            const uint8_t *rp = cur + (y + 1) * w;
            uint8_t *dst = nxt + y * w;
            for (int x = xs; x <= xe; x++) {
                if (!r0[x]) continue;
                if (rm[x - 1] & rm[x] & rm[x + 1] &
                    r0[x - 1] &         r0[x + 1] &
                    rp[x - 1] & rp[x] & rp[x + 1]) {
                    dst[x] = 1;
                }
            }
        }
        uint8_t *tmp = cur;
        cur = nxt;
        nxt = tmp;
        if (x0 < 1) x0 = 1;
        if (y0 < 1) y0 = 1;
        if (x1 > w - 2) x1 = w - 2;
        if (y1 > h - 2) y1 = h - 2;
        if (x1 < x0 || y1 < y0) {
            break;
        }
    }

    memset(out_depth, 0, n * sizeof(uint16_t));
    int ox0 = w, oy0 = h, ox1 = -1, oy1 = -1;
    int pts = 0;
    if (x1 >= x0 && y1 >= y0) {
        for (int y = y0; y <= y1; y++) {
            int row = y * w;
            for (int x = x0; x <= x1; x++) {
                if (cur[row + x]) {
                    out_depth[row + x] = depth[row + x];
                    pts++;
                    if (x < ox0) ox0 = x;
                    if (x > ox1) ox1 = x;
                    if (y < oy0) oy0 = y;
                    if (y > oy1) oy1 = y;
                }
            }
        }
    }

    if (out_bbox) {
        if (pts > 0) {
            out_bbox[0] = ox0;
            out_bbox[1] = oy0;
            out_bbox[2] = ox1 - ox0 + 1;
            out_bbox[3] = oy1 - oy0 + 1;
        } else {
            out_bbox[0] = out_bbox[1] = out_bbox[2] = out_bbox[3] = 0;
        }
    }

    free(m1);
    free(m2);
    return pts;
}

/* --- 2px 4-neighbour edge bleed + mean foreground fill for bbox JPEG ----- */
/*
 * src:              pointer to top-left of bbox in source image (BGRA/BGR/RGB)
 * src_row_stride:   bytes between consecutive rows in src
 * src_pix_stride:   bytes between consecutive pixels in src (3 or 4, or strided)
 * src_is_bgr:       1 if src channel order is B,G,R(,A), 0 if R,G,B(,A)
 * mask:             pointer to top-left of bbox in uint8/bool mask (nonzero=fg)
 * mask_row_stride:  bytes between consecutive rows in mask
 * mask_col_stride:  bytes between consecutive cols in mask
 * w, h:             bbox dimensions
 * iters:            edge-dilation passes (default 2)
 * out_is_bgr:       1 to write B,G,R (for OpenCV), 0 to write R,G,B (for Pillow)
 * out_buf:          contiguous (h, w, 3) uint8 output buffer
 */
int bleed_mean_fill_c(const uint8_t *src, int src_row_stride, int src_pix_stride,
                      int src_is_bgr,
                      const uint8_t *mask, int mask_row_stride, int mask_col_stride,
                      int w, int h, int iters, int out_is_bgr,
                      uint8_t *out_buf) {
    if (!src || !mask || !out_buf || w <= 0 || h <= 0) {
        return 0;
    }
    size_t n = (size_t)w * (size_t)h;
    uint8_t *mcur = (uint8_t *)malloc(n);
    uint8_t *mnxt = (iters > 0) ? (uint8_t *)malloc(n) : NULL;
    if (!mcur || (iters > 0 && !mnxt)) {
        free(mcur);
        free(mnxt);
        return -1;
    }

    int swap_rb = (src_is_bgr != out_is_bgr) ? 1 : 0;
    uint64_t s0 = 0, s1 = 0, s2 = 0, cnt = 0;

    for (int y = 0; y < h; y++) {
        const uint8_t *srow = src + (size_t)y * (size_t)src_row_stride;
        const uint8_t *mrow = mask + (size_t)y * (size_t)mask_row_stride;
        uint8_t *orow = out_buf + (size_t)y * (size_t)w * 3u;
        uint8_t *mcrow = mcur + (size_t)y * (size_t)w;
        for (int x = 0; x < w; x++) {
            uint8_t mk = mrow[(size_t)x * (size_t)mask_col_stride] ? 1u : 0u;
            mcrow[x] = mk;
            if (mk) {
                const uint8_t *p = srow + (size_t)x * (size_t)src_pix_stride;
                uint8_t c0 = swap_rb ? p[2] : p[0];
                uint8_t c1 = p[1];
                uint8_t c2 = swap_rb ? p[0] : p[2];
                orow[x * 3 + 0] = c0;
                orow[x * 3 + 1] = c1;
                orow[x * 3 + 2] = c2;
                s0 += c0;
                s1 += c1;
                s2 += c2;
                cnt++;
            }
        }
    }

    uint8_t m0 = cnt ? (uint8_t)((s0 + cnt / 2) / cnt) : 0;
    uint8_t m1 = cnt ? (uint8_t)((s1 + cnt / 2) / cnt) : 0;
    uint8_t m2 = cnt ? (uint8_t)((s2 + cnt / 2) / cnt) : 0;

    for (int it = 0; it < iters && cnt > 0 && cnt < n; it++) {
        memcpy(mnxt, mcur, n);
        int filled_any = 0;
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                size_t idx = (size_t)y * (size_t)w + (size_t)x;
                if (mcur[idx]) continue;
                int a0 = 0, a1 = 0, a2 = 0, ac = 0;
                if (y > 0 && mcur[idx - w]) {
                    size_t j = (idx - w) * 3u;
                    a0 += out_buf[j]; a1 += out_buf[j + 1]; a2 += out_buf[j + 2];
                    ac++;
                }
                if (y + 1 < h && mcur[idx + w]) {
                    size_t j = (idx + w) * 3u;
                    a0 += out_buf[j]; a1 += out_buf[j + 1]; a2 += out_buf[j + 2];
                    ac++;
                }
                if (x > 0 && mcur[idx - 1]) {
                    size_t j = (idx - 1) * 3u;
                    a0 += out_buf[j]; a1 += out_buf[j + 1]; a2 += out_buf[j + 2];
                    ac++;
                }
                if (x + 1 < w && mcur[idx + 1]) {
                    size_t j = (idx + 1) * 3u;
                    a0 += out_buf[j]; a1 += out_buf[j + 1]; a2 += out_buf[j + 2];
                    ac++;
                }
                if (ac > 0) {
                    size_t dst = idx * 3u;
                    out_buf[dst + 0] = (uint8_t)(a0 / ac);
                    out_buf[dst + 1] = (uint8_t)(a1 / ac);
                    out_buf[dst + 2] = (uint8_t)(a2 / ac);
                    mnxt[idx] = 1;
                    cnt++;
                    filled_any = 1;
                }
            }
        }
        uint8_t *tmp = mcur;
        mcur = mnxt;
        mnxt = tmp;
        if (!filled_any) {
            break;
        }
    }

    for (size_t i = 0; i < n; i++) {
        if (!mcur[i]) {
            out_buf[i * 3 + 0] = m0;
            out_buf[i * 3 + 1] = m1;
            out_buf[i * 3 + 2] = m2;
        }
    }

    free(mcur);
    free(mnxt);
    return 0;
}
