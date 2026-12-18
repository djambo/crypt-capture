/*
 * Fast GIL-releasing per-pixel One-Euro temporal depth filter (central).
 *
 * Matches central/temporal_denoise.py's NumPy implementation on valid/invalid
 * masks and One-Euro math, while skipping zero runs 4 pixels at a time (uint64)
 * and running with zero temporary allocations and the Python GIL released.
 */

#include <math.h>
#include <stdint.h>
#include <string.h>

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
