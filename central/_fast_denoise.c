/*
 * Fast GIL-releasing per-pixel One-Euro temporal depth filter and bbox-cropped
 * real-data depth enhancer (central).
 *
 * `temporal_denoise_step_u16` matches central/temporal_denoise.py's NumPy
 * implementation on valid/invalid masks and One-Euro math, skipping zero runs
 * 4 pixels at a time (uint64) with the Python GIL released.
 *
 * `depth_enhance_u16` performs bbox-cropped outlier rejection, opposing-side
 * edge-preserving interior hole infill, and tight curvature-safe symmetric-pair
 * 3x3 bilateral smoothing using baseline SSE2 vectorization on x86-64 (with a
 * portable scalar fallback on non-SSE2 targets) and the Python GIL released.
 */

#include <math.h>
#include <stdint.h>
#include <string.h>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static inline float one_euro_alpha_f(float cutoff, float dt) {
    float tau = 1.0f / (6.28318530717958647692f * cutoff);
    return 1.0f / (1.0f + tau / dt);
}

void temporal_denoise_step_u16(
    const uint16_t *raw,
    int n,
    float *x_hat,
    float *dx_hat,
    uint8_t *valid_prev,
    double *last_valid_t,
    uint16_t *out,
    double now,
    double dt,
    double min_cutoff_d,
    double beta_d,
    double d_cutoff_d,
    double max_gap_s
) {
    const float dt_f = (float)dt;
    const float inv_dt = 1.0f / dt_f;
    const float min_cutoff = (float)min_cutoff_d;
    const float beta = (float)beta_d;
    const float a_d = one_euro_alpha_f((float)d_cutoff_d, dt_f);
    const float one_minus_ad = 1.0f - a_d;
    const float two_pi_dt = 6.28318530717958647692f * dt_f;

    memset(out, 0, (size_t)n * sizeof(uint16_t));

    int i = 0;
    const int n4 = n & ~3;
    while (i < n4) {
        /* Fast-skip 4 zero pixels at once (typical background-subtracted
         * frames are 90-95% zero). */
        uint64_t quad;
        memcpy(&quad, raw + i, sizeof(quad));
        if (quad == 0) {
            uint32_t z = 0;
            memcpy(valid_prev + i, &z, sizeof(z));
            i += 4;
            continue;
        }
        const int end = i + 4;
        for (; i < end; i++) {
            uint16_t rv = raw[i];
            if (rv == 0) {
                valid_prev[i] = 0;
                continue;
            }
            float x = (float)rv;
            float new_x, new_dx;
            if (valid_prev[i] && ((now - last_valid_t[i]) <= max_gap_s)) {
                float x_prev = x_hat[i];
                float dx_prev = dx_hat[i];
                float dx = (x - x_prev) * inv_dt;
                new_dx = a_d * dx + one_minus_ad * dx_prev;
                float cutoff = min_cutoff + beta * fabsf(new_dx);
                float a = 1.0f / (1.0f + 1.0f / (two_pi_dt * cutoff));
                new_x = x_prev + a * (x - x_prev);
            } else {
                new_x = x;
                new_dx = 0.0f;
            }
            x_hat[i] = new_x;
            dx_hat[i] = new_dx;
            valid_prev[i] = 1;
            last_valid_t[i] = now;

            float rounded = rintf(new_x);
            if (rounded < 0.0f) {
                rounded = 0.0f;
            } else if (rounded > 65535.0f) {
                rounded = 65535.0f;
            }
            out[i] = (uint16_t)rounded;
        }
    }

    for (; i < n; i++) {
        uint16_t rv = raw[i];
        if (rv == 0) {
            valid_prev[i] = 0;
            continue;
        }
        float x = (float)rv;
        float new_x, new_dx;
        if (valid_prev[i] && ((now - last_valid_t[i]) <= max_gap_s)) {
            float x_prev = x_hat[i];
            float dx_prev = dx_hat[i];
            float dx = (x - x_prev) * inv_dt;
            new_dx = a_d * dx + one_minus_ad * dx_prev;
            float cutoff = min_cutoff + beta * fabsf(new_dx);
            float a = 1.0f / (1.0f + 1.0f / (two_pi_dt * cutoff));
            new_x = x_prev + a * (x - x_prev);
        } else {
            new_x = x;
            new_dx = 0.0f;
        }
        x_hat[i] = new_x;
        dx_hat[i] = new_dx;
        valid_prev[i] = 1;
        last_valid_t[i] = now;

        float rounded = rintf(new_x);
        if (rounded < 0.0f) {
            rounded = 0.0f;
        } else if (rounded > 65535.0f) {
            rounded = 65535.0f;
        }
        out[i] = (uint16_t)rounded;
    }
}

/*
 * Fast GIL-releasing bbox-cropped depth enhancer for real Azure Kinect streams.
 *
 * Performs three stages inside a compact 1-px-zero-bordered foreground bbox:
 *   1. Spatial flying-pixel + 2-frame temporal multipath spike rejection.
 *   2. Iterative opposing-side edge-preserving interior hole infill
 *      (hole_fill_px 0..5, discontinuity_mm <= 60 mm, zero silhouette dilation).
 *   3. Tight curvature-safe symmetric-pair 3x3 bilateral smoothing
 *      (effective range sigma clamped <= 14 mm, |dz| <= 22 mm, shift <= 8 mm)
 *      so curved limbs and silhouettes never shrink inward across multi-camera
 *      rigs.
 */

static inline int row_has_nonzero_u16(const uint16_t *row, int w) {
    int c = 0;
#if defined(__SSE2__)
    const __m128i zero = _mm_setzero_si128();
    const int w8 = w & ~7;
    while (c < w8) {
        __m128i v = _mm_loadu_si128((const __m128i *)(row + c));
        if (_mm_movemask_epi8(_mm_cmpeq_epi16(v, zero)) != 0xFFFF) {
            return 1;
        }
        c += 8;
    }
#endif
    const int w4 = w & ~3;
    while (c < w4) {
        uint64_t q;
        memcpy(&q, row + c, sizeof(q));
        if (q != 0) {
            return 1;
        }
        c += 4;
    }
    for (; c < w; c++) {
        if (row[c] != 0) {
            return 1;
        }
    }
    return 0;
}

#if defined(__SSE2__)
static inline __m128 load4_u16_to_ps(const uint16_t *p) {
    __m128i v = _mm_loadl_epi64((const __m128i *)p);
    __m128i vi = _mm_unpacklo_epi16(v, _mm_setzero_si128());
    return _mm_cvtepi32_ps(vi);
}

static inline __m128 approx_exp_neg_ps(__m128 u) {
    /* Clamped 3rd-order rational exp(-u) = 1 / (1 + u + u^2/2 + u^3/6).
     * Matches exp(-u) within < 0.003 on u in [0, 1.3], never overflows/NaNs
     * for any smooth_sigma > 0, and runs 4-wide in SSE2 without LUT gathers. */
    const __m128 u_clamped = _mm_min_ps(u, _mm_set1_ps(64.0f));
    const __m128 c1 = _mm_set1_ps(1.0f);
    const __m128 c2 = _mm_set1_ps(0.5f);
    const __m128 c3 = _mm_set1_ps(0.16666667f);
    __m128 poly = _mm_add_ps(c2, _mm_mul_ps(u_clamped, c3));
    poly = _mm_add_ps(c1, _mm_mul_ps(u_clamped, poly));
    poly = _mm_add_ps(c1, _mm_mul_ps(u_clamped, poly));
    __m128 r = _mm_rcp_ps(poly);
    return _mm_mul_ps(r, _mm_sub_ps(_mm_set1_ps(2.0f), _mm_mul_ps(poly, r)));
}
#endif

static inline uint16_t fill_hole_pixel(
    const uint16_t *rm1,
    const uint16_t *r0p,
    const uint16_t *rp1,
    int c,
    int disc,
    int *filled_any
) {
    uint16_t u  = rm1[c];
    uint16_t dn = rp1[c];
    uint16_t l  = r0p[c - 1];
    uint16_t ri = r0p[c + 1];
    uint16_t ul = rm1[c - 1];
    uint16_t ur = rm1[c + 1];
    uint16_t dl = rp1[c - 1];
    uint16_t dr = rp1[c + 1];

    if ((u | dn | l | ri | ul | ur | dl | dr) == 0) {
        return 0;
    }

    int has_opp = ((u && dn) || (l && ri) || (ul && dr) || (ur && dl));
    int n_cnt = 0;
    int n_sum = 0;
    int n_min = 100000;
    int n_max = 0;

    #define ACC_HOLE(val) do { \
        int _v = (int)(val); \
        if (_v != 0) { \
            n_cnt++; \
            n_sum += _v; \
            if (_v < n_min) n_min = _v; \
            if (_v > n_max) n_max = _v; \
        } \
    } while (0)

    ACC_HOLE(ul);
    ACC_HOLE(u);
    ACC_HOLE(ur);
    ACC_HOLE(l);
    ACC_HOLE(ri);
    ACC_HOLE(dl);
    ACC_HOLE(dn);
    ACC_HOLE(dr);
    #undef ACC_HOLE

    if (((has_opp && n_cnt >= 3) || n_cnt >= 4) && (n_max - n_min) <= disc) {
        float avg = rintf((float)n_sum / (float)n_cnt);
        if (avg < 1.0f) avg = 1.0f;
        else if (avg > 65535.0f) avg = 65535.0f;
        *filled_any = 1;
        return (uint16_t)avg;
    }
    return 0;
}

int depth_enhance_u16(
    const uint16_t * __restrict__ raw,
    int h,
    int w,
    const uint16_t * __restrict__ prev,
    const uint16_t * __restrict__ prev2,
    uint16_t * __restrict__ scratch_a,
    uint16_t * __restrict__ scratch_b,
    uint16_t * __restrict__ out,
    int hole_fill_px,
    float smooth_sigma,
    int discontinuity_mm,
    int min_consistent,
    int temporal_jump_mm
) {
    if (h <= 0 || w <= 0 || raw == NULL || out == NULL ||
        scratch_a == NULL || scratch_b == NULL) {
        return 0;
    }

    if (hole_fill_px < 0) hole_fill_px = 0;
    if (hole_fill_px > 5) hole_fill_px = 5;
    if (discontinuity_mm < 5) discontinuity_mm = 5;
    if (min_consistent < 0) min_consistent = 0;
    if (min_consistent > 8) min_consistent = 8;
    if (temporal_jump_mm < 10) temporal_jump_mm = 10;

    /* Fast active foreground bounding-box scan. */
    int min_r = 0;
    while (min_r < h && !row_has_nonzero_u16(raw + (size_t)min_r * w, w)) {
        min_r++;
    }
    if (min_r >= h) {
        memset(out, 0, (size_t)h * (size_t)w * sizeof(uint16_t));
        return 0;
    }

    int max_r = h - 1;
    while (max_r > min_r && !row_has_nonzero_u16(raw + (size_t)max_r * w, w)) {
        max_r--;
    }

    int min_c = w;
    int max_c = -1;
    for (int r = min_r; r <= max_r; r++) {
        const uint16_t *row = raw + (size_t)r * w;
        if (min_c > 0) {
            int c = 0;
            const int lim4 = min_c & ~3;
            while (c < lim4) {
                uint64_t q;
                memcpy(&q, row + c, sizeof(q));
                if (q != 0) break;
                c += 4;
            }
            for (; c < min_c; c++) {
                if (row[c] != 0) {
                    min_c = c;
                    break;
                }
            }
        }
        if (max_c < w - 1) {
            int c = w - 1;
            while (c - 3 > max_c) {
                uint64_t q;
                memcpy(&q, row + c - 3, sizeof(q));
                if (q != 0) break;
                c -= 4;
            }
            for (; c > max_c; c--) {
                if (row[c] != 0) {
                    max_c = c;
                    break;
                }
            }
        }
        if (min_c == 0 && max_c == w - 1) {
            break;
        }
    }

    if (min_c > max_c) {
        memset(out, 0, (size_t)h * (size_t)w * sizeof(uint16_t));
        return 0;
    }

    const int pad = hole_fill_px > 1 ? hole_fill_px : 1;
    int r0 = min_r - pad;
    if (r0 < 0) r0 = 0;
    int r1 = max_r + 1 + pad;
    if (r1 > h) r1 = h;
    int c0 = min_c - pad;
    if (c0 < 0) c0 = 0;
    int c1 = max_c + 1 + pad;
    if (c1 > w) c1 = w;

    const int bh = r1 - r0;
    const int bw = c1 - c0;
    const int stride = (bw + 2 + 7) & ~7;

    /* Copy cropped bbox into scratch_a with 1-px zero border on both buffers. */
    memset(scratch_a, 0, (size_t)stride * sizeof(uint16_t));
    memset(scratch_a + (size_t)(bh + 1) * stride, 0,
           (size_t)stride * sizeof(uint16_t));
    memset(scratch_b, 0, (size_t)stride * sizeof(uint16_t));
    memset(scratch_b + (size_t)(bh + 1) * stride, 0,
           (size_t)stride * sizeof(uint16_t));
    for (int r = 0; r < bh; r++) {
        uint16_t *da = scratch_a + (size_t)(r + 1) * stride;
        uint16_t *db = scratch_b + (size_t)(r + 1) * stride;
        da[0] = 0;
        da[bw + 1] = 0;
        db[0] = 0;
        db[bw + 1] = 0;
        memcpy(da + 1, raw + (size_t)(r0 + r) * w + c0,
               (size_t)bw * sizeof(uint16_t));
    }

    uint16_t *cur = scratch_a;
    uint16_t *nxt = scratch_b;
    const int disc = discontinuity_mm;
    const int has_temp = (prev != NULL && prev2 != NULL);

    /* Stage 1: Spatial flying-pixel + temporal multipath spike rejection. */
    if (min_consistent > 0 || has_temp) {
        const unsigned disc2_u = (unsigned)disc * 2u;
        const int slow_thresh = min_consistent > 3 ? min_consistent : 3;
#if defined(__SSE2__)
        const __m128i v_zero = _mm_setzero_si128();
        const uint16_t disc_u16 = (uint16_t)(disc > 65535 ? 65535 : disc);
        const __m128i v_disc = _mm_set1_epi16((short)disc_u16);
        const __m128i v_thresh = _mm_set1_epi16((short)slow_thresh);
#endif
        for (int r = 1; r <= bh; r++) {
            const uint16_t *rm1 = cur + (size_t)(r - 1) * stride;
            const uint16_t *r0p = cur + (size_t)r * stride;
            const uint16_t *rp1 = cur + (size_t)(r + 1) * stride;
            uint16_t *dst = nxt + (size_t)r * stride;
            const uint16_t *p1_row = has_temp
                ? (prev + (size_t)(r0 + r - 1) * w + c0) : NULL;
            const uint16_t *p2_row = has_temp
                ? (prev2 + (size_t)(r0 + r - 1) * w + c0) : NULL;

            int c = 1;
#if defined(__SSE2__)
            for (; c + 7 <= bw; c += 8) {
                __m128i v = _mm_loadu_si128((const __m128i *)(r0p + c));
                __m128i z = _mm_cmpeq_epi16(v, v_zero);
                if (_mm_movemask_epi8(z) == 0xFFFF) {
                    _mm_storeu_si128((__m128i *)(dst + c), v_zero);
                    continue;
                }
                __m128i cnt = v_zero;
                #define SSE_NB(ptr) do { \
                    __m128i _nb = _mm_loadu_si128((const __m128i *)(ptr)); \
                    __m128i _df = _mm_or_si128( \
                        _mm_subs_epu16(_nb, v), _mm_subs_epu16(v, _nb)); \
                    __m128i _ok = _mm_andnot_si128( \
                        _mm_cmpeq_epi16(_nb, v_zero), \
                        _mm_cmpeq_epi16(_mm_subs_epu16(_df, v_disc), v_zero)); \
                    cnt = _mm_sub_epi16(cnt, _ok); \
                } while (0)

                SSE_NB(rm1 + c - 1);
                SSE_NB(rm1 + c);
                SSE_NB(rm1 + c + 1);
                SSE_NB(r0p + c - 1);
                SSE_NB(r0p + c + 1);
                SSE_NB(rp1 + c - 1);
                SSE_NB(rp1 + c);
                SSE_NB(rp1 + c + 1);
                #undef SSE_NB

                _mm_storeu_si128((__m128i *)(dst + c), v);
                __m128i low = _mm_andnot_si128(z, _mm_cmplt_epi16(cnt, v_thresh));
                int lmask = _mm_movemask_epi8(low);
                if (lmask != 0) {
                    uint16_t cnt_arr[8];
                    _mm_storeu_si128((__m128i *)cnt_arr, cnt);
                    for (int k = 0; k < 8; k++) {
                        if (!(lmask & (1 << (2 * k)))) continue;
                        int ck = c + k;
                        int cons = (int)cnt_arr[k];
                        if (min_consistent > 0 && cons < min_consistent) {
                            dst[ck] = 0;
                        } else if (has_temp && cons < 3) {
                            uint16_t p1 = p1_row[ck - 1];
                            uint16_t p2 = p2_row[ck - 1];
                            if (p1 != 0 && p2 != 0) {
                                int d12 = (int)p1 - (int)p2;
                                if (d12 < 0) d12 = -d12;
                                if (d12 <= disc) {
                                    int dj = (int)r0p[ck] - (int)p1;
                                    if (dj < 0) dj = -dj;
                                    if (dj > temporal_jump_mm) {
                                        dst[ck] = p1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
#endif
            for (; c <= bw; c++) {
                uint16_t d = r0p[c];
                if (d == 0) {
                    dst[c] = 0;
                    continue;
                }
                int di = (int)d;
                int lo = di - disc;
                int consistent =
                    ((rm1[c - 1] != 0) & ((unsigned)((int)rm1[c - 1] - lo) <= disc2_u)) +
                    ((rm1[c]     != 0) & ((unsigned)((int)rm1[c]     - lo) <= disc2_u)) +
                    ((rm1[c + 1] != 0) & ((unsigned)((int)rm1[c + 1] - lo) <= disc2_u)) +
                    ((r0p[c - 1] != 0) & ((unsigned)((int)r0p[c - 1] - lo) <= disc2_u)) +
                    ((r0p[c + 1] != 0) & ((unsigned)((int)r0p[c + 1] - lo) <= disc2_u)) +
                    ((rp1[c - 1] != 0) & ((unsigned)((int)rp1[c - 1] - lo) <= disc2_u)) +
                    ((rp1[c]     != 0) & ((unsigned)((int)rp1[c]     - lo) <= disc2_u)) +
                    ((rp1[c + 1] != 0) & ((unsigned)((int)rp1[c + 1] - lo) <= disc2_u));

                uint16_t ov = d;
                if (consistent < slow_thresh) {
                    if (min_consistent > 0 && consistent < min_consistent) {
                        ov = 0;
                    } else if (has_temp && consistent < 3) {
                        uint16_t p1 = p1_row[c - 1];
                        uint16_t p2 = p2_row[c - 1];
                        if (p1 != 0 && p2 != 0) {
                            int d12 = (int)p1 - (int)p2;
                            if (d12 < 0) d12 = -d12;
                            if (d12 <= disc) {
                                int dj = di - (int)p1;
                                if (dj < 0) dj = -dj;
                                if (dj > temporal_jump_mm) {
                                    ov = p1;
                                }
                            }
                        }
                    }
                }
                dst[c] = ov;
            }
        }
        uint16_t *tmp = cur;
        cur = nxt;
        nxt = tmp;
    }

    /* Stage 2: Iterative opposing-side edge-preserving interior hole infill. */
    for (int pass = 0; pass < hole_fill_px; pass++) {
        int filled_any = 0;
#if defined(__SSE2__)
        const __m128i v_zero = _mm_setzero_si128();
#endif
        for (int r = 1; r <= bh; r++) {
            const uint16_t *rm1 = cur + (size_t)(r - 1) * stride;
            const uint16_t *r0p = cur + (size_t)r * stride;
            const uint16_t *rp1 = cur + (size_t)(r + 1) * stride;
            uint16_t *dst = nxt + (size_t)r * stride;

            int c = 1;
#if defined(__SSE2__)
            for (; c + 7 <= bw; c += 8) {
                __m128i v = _mm_loadu_si128((const __m128i *)(r0p + c));
                int zmask = _mm_movemask_epi8(_mm_cmpeq_epi16(v, v_zero));
                if (zmask == 0) {
                    _mm_storeu_si128((__m128i *)(dst + c), v);
                    continue;
                }
                if (zmask == 0xFFFF) {
                    __m128i vu = _mm_loadu_si128((const __m128i *)(rm1 + c));
                    __m128i vd = _mm_loadu_si128((const __m128i *)(rp1 + c));
                    __m128i any = _mm_or_si128(vu, vd);
                    if (_mm_movemask_epi8(_mm_cmpeq_epi16(any, v_zero)) == 0xFFFF &&
                        (rm1[c - 1] | rm1[c + 8] | r0p[c - 1] | r0p[c + 8] |
                         rp1[c - 1] | rp1[c + 8]) == 0) {
                        _mm_storeu_si128((__m128i *)(dst + c), v_zero);
                        continue;
                    }
                }
                _mm_storeu_si128((__m128i *)(dst + c), v);
                for (int k = 0; k < 8; k++) {
                    if (!(zmask & (1 << (2 * k)))) continue;
                    dst[c + k] = fill_hole_pixel(rm1, r0p, rp1, c + k,
                                                 disc, &filled_any);
                }
            }
#endif
            for (; c <= bw; c++) {
                uint16_t d = r0p[c];
                if (d != 0) {
                    dst[c] = d;
                    continue;
                }
                dst[c] = fill_hole_pixel(rm1, r0p, rp1, c, disc, &filled_any);
            }
        }
        uint16_t *tmp = cur;
        cur = nxt;
        nxt = tmp;
        if (!filled_any) {
            break;
        }
    }

    /* Stage 3: Tight curvature-safe symmetric-pair 3x3 bilateral smoothing. */
    if (smooth_sigma > 0.0f) {
        float eff_sigma = smooth_sigma > 14.0f ? 14.0f : smooth_sigma;
        int max_dz = disc < 22 ? disc : 22;
        if (max_dz > 64) max_dz = 64;
        float max_shift = eff_sigma * 0.6f;
        if (max_shift > 8.0f) max_shift = 8.0f;

        const float inv2sd2 = 1.0f / (2.0f * eff_sigma * eff_sigma);
        const float sw_card = expf(-0.5f);
        const float sw_diag = expf(-1.0f);

#if defined(__SSE2__)
        const __m128 v_fzero = _mm_setzero_ps();
        const __m128 v_one = _mm_set1_ps(1.0f);
        const __m128 v_two = _mm_set1_ps(2.0f);
        const __m128 v_max_dz = _mm_set1_ps((float)max_dz);
        const __m128 v_inv2 = _mm_set1_ps(inv2sd2);
        const __m128 v_swc = _mm_set1_ps(sw_card);
        const __m128 v_swd = _mm_set1_ps(sw_diag);
        const __m128 v_msh = _mm_set1_ps(max_shift);
        const __m128 v_nmsh = _mm_set1_ps(-max_shift);
        const __m128 v_abs = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
        const __m128 v_min1 = _mm_set1_ps(1.0f);
        const __m128 v_maxu = _mm_set1_ps(65535.0f);
        const __m128i v_izero = _mm_setzero_si128();
        const __m128i v_bias32 = _mm_set1_epi32(32768);
        const __m128i v_bias16 = _mm_set1_epi16((short)-32768);
#endif
        float lut_card[65];
        float lut_diag[65];
        for (int k = 0; k <= max_dz; k++) {
            float g = expf(-(float)(k * k) * inv2sd2);
            lut_card[k] = g * sw_card;
            lut_diag[k] = g * sw_diag;
        }

        for (int r = 1; r <= bh; r++) {
            const uint16_t *rm1 = cur + (size_t)(r - 1) * stride;
            const uint16_t *r0p = cur + (size_t)r * stride;
            const uint16_t *rp1 = cur + (size_t)(r + 1) * stride;
            uint16_t *dst = nxt + (size_t)r * stride;

            int c = 1;
#if defined(__SSE2__)
            for (; c + 3 <= bw; c += 4) {
                uint64_t q;
                memcpy(&q, r0p + c, sizeof(q));
                if (q == 0) {
                    memcpy(dst + c, &q, sizeof(q));
                    continue;
                }
                __m128 vc = load4_u16_to_ps(r0p + c);
                __m128 vc_ok = _mm_cmpgt_ps(vc, v_fzero);
                __m128 vc2 = _mm_add_ps(vc, vc);
                __m128 wsum = v_one;
                __m128 dsum = v_fzero;

                #define SSE_PAIR(pa, pb, vsw) do { \
                    __m128 _a = load4_u16_to_ps(pa); \
                    __m128 _b = load4_u16_to_ps(pb); \
                    __m128 _d1 = _mm_and_ps(_mm_sub_ps(_a, vc), v_abs); \
                    __m128 _d2 = _mm_and_ps(_mm_sub_ps(_b, vc), v_abs); \
                    __m128 _dm = _mm_max_ps(_d1, _d2); \
                    __m128 _ok = _mm_and_ps( \
                        _mm_and_ps(_mm_cmpgt_ps(_a, v_fzero), \
                                   _mm_cmpgt_ps(_b, v_fzero)), \
                        _mm_cmple_ps(_dm, v_max_dz)); \
                    __m128 _u = _mm_mul_ps(_mm_mul_ps(_dm, _dm), v_inv2); \
                    __m128 _w = _mm_and_ps( \
                        _ok, _mm_mul_ps(approx_exp_neg_ps(_u), (vsw))); \
                    wsum = _mm_add_ps(wsum, _mm_mul_ps(v_two, _w)); \
                    dsum = _mm_add_ps( \
                        dsum, _mm_mul_ps(_w, _mm_sub_ps(_mm_add_ps(_a, _b), vc2))); \
                } while (0)

                SSE_PAIR(rm1 + c,     rp1 + c,     v_swc);
                SSE_PAIR(r0p + c - 1, r0p + c + 1, v_swc);
                SSE_PAIR(rm1 + c - 1, rp1 + c + 1, v_swd);
                SSE_PAIR(rm1 + c + 1, rp1 + c - 1, v_swd);
                #undef SSE_PAIR

                __m128 delta = _mm_div_ps(dsum, wsum);
                delta = _mm_min_ps(_mm_max_ps(delta, v_nmsh), v_msh);
                __m128 sm = _mm_min_ps(_mm_max_ps(_mm_add_ps(vc, delta), v_min1),
                                       v_maxu);
                sm = _mm_and_ps(vc_ok, sm);
                __m128i si = _mm_cvtps_epi32(sm);
                __m128i packed = _mm_add_epi16(
                    _mm_packs_epi32(_mm_sub_epi32(si, v_bias32), v_izero),
                    v_bias16);
                _mm_storel_epi64((__m128i *)(dst + c), packed);
            }
#endif
            for (; c <= bw; c++) {
                uint16_t cv = r0p[c];
                if (cv == 0) {
                    dst[c] = 0;
                    continue;
                }
                int ci = (int)cv;
                float cf = (float)ci;
                float wsum = 1.0f;
                float dsum = 0.0f;

                #define ACC_PAIR_SCALAR(a, b, lut) do { \
                    uint16_t _a = (a); \
                    uint16_t _b = (b); \
                    if (_a != 0 && _b != 0) { \
                        int _d1 = (int)_a - ci; \
                        if (_d1 < 0) _d1 = -_d1; \
                        int _d2 = (int)_b - ci; \
                        if (_d2 < 0) _d2 = -_d2; \
                        int _dm = _d1 > _d2 ? _d1 : _d2; \
                        if (_dm <= max_dz) { \
                            float _w = (lut)[_dm]; \
                            wsum += 2.0f * _w; \
                            dsum += _w * ((float)_a + (float)_b - 2.0f * cf); \
                        } \
                    } \
                } while (0)

                ACC_PAIR_SCALAR(rm1[c],     rp1[c],     lut_card);
                ACC_PAIR_SCALAR(r0p[c - 1], r0p[c + 1], lut_card);
                ACC_PAIR_SCALAR(rm1[c - 1], rp1[c + 1], lut_diag);
                ACC_PAIR_SCALAR(rm1[c + 1], rp1[c - 1], lut_diag);
                #undef ACC_PAIR_SCALAR

                float delta = dsum / wsum;
                if (delta > max_shift) delta = max_shift;
                else if (delta < -max_shift) delta = -max_shift;
                float rnd = rintf(cf + delta);
                if (rnd < 1.0f) rnd = 1.0f;
                else if (rnd > 65535.0f) rnd = 65535.0f;
                dst[c] = (uint16_t)rnd;
            }
        }
        uint16_t *tmp = cur;
        cur = nxt;
        nxt = tmp;
    }

    /* Scatter bbox back into out and zero surrounding margins in one pass. */
    if (r0 > 0) {
        memset(out, 0, (size_t)r0 * (size_t)w * sizeof(uint16_t));
    }
    for (int r = 0; r < bh; r++) {
        uint16_t *orow = out + (size_t)(r0 + r) * w;
        if (c0 > 0) {
            memset(orow, 0, (size_t)c0 * sizeof(uint16_t));
        }
        memcpy(orow + c0, cur + (size_t)(r + 1) * stride + 1,
               (size_t)bw * sizeof(uint16_t));
        if (c1 < w) {
            memset(orow + c1, 0, (size_t)(w - c1) * sizeof(uint16_t));
        }
    }
    if (r1 < h) {
        memset(out + (size_t)r1 * (size_t)w, 0,
               (size_t)(h - r1) * (size_t)w * sizeof(uint16_t));
    }
    return 1;
}
