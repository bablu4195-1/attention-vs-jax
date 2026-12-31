/*
 * attn_c.c - causal self-attention, forward and backward, in plain C on the CPU.
 * The baseline for attn_bench.cu: same math, fp32, (B, T, H, 64) layout, scale 1/8.
 * Parallel over (batch, head) with OpenMP; the inner loops over the 64 channels
 * are left to the compiler to vectorise.
 *
 * Build:  gcc -O3 -march=native -fopenmp -shared -fPIC attn_c.c -o libattn_c.so -lm
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define HS 64

static float dot64(const float *a, const float *b) {
    float s = 0.0f;
    for (int i = 0; i < HS; i++) s += a[i] * b[i];
    return s;
}
/* o and lse (B, H, T) written; q k v o are (B, T, H, 64) */
void attn_c_forward(const float *q, const float *k, const float *v, float *o, float *lse, int B, int T, int H) {
    const float scale = 0.125f;
    const size_t rs = (size_t)H * HS;
#pragma omp parallel
    {
        float *s = malloc(sizeof(float) * T);
#pragma omp for collapse(2) schedule(dynamic)
        for (int b = 0; b < B; b++)
            for (int h = 0; h < H; h++) {
                size_t base = (size_t)b * T * rs + (size_t)h * HS;
                for (int t = 0; t < T; t++) {
                    const float *qt = q + base + t * rs;
                    float m = -1e30f;
                    for (int j = 0; j <= t; j++) {
                        s[j] = dot64(qt, k + base + j * rs) * scale;
                        if (s[j] > m) m = s[j];
                    }
                    float l = 0.0f;
                    for (int j = 0; j <= t; j++) { s[j] = expf(s[j] - m); l += s[j]; }
                    float acc[HS] = {0};
                    for (int j = 0; j <= t; j++) {
                        const float *vj = v + base + j * rs, p = s[j];
                        for (int i = 0; i < HS; i++) acc[i] += p * vj[i];
                    }
                    float *ot = o + base + t * rs, inv = 1.0f / l;
                    for (int i = 0; i < HS; i++) ot[i] = acc[i] * inv;
                    lse[((size_t)b * H + h) * T + t] = m + logf(l);
                }
            }
        free(s);
    }
}
/* dq dk dv (B, T, H, 64) written, from dO and the forward's o and lse */
void attn_c_backward(const float *q, const float *k, const float *v, const float *o, const float *dO,
                     const float *lse, float *dq, float *dk, float *dv, int B, int T, int H) {
    const float scale = 0.125f;
    const size_t rs = (size_t)H * HS;
#pragma omp parallel for collapse(2) schedule(dynamic)
    for (int b = 0; b < B; b++)
        for (int h = 0; h < H; h++) {
            size_t base = (size_t)b * T * rs + (size_t)h * HS;
            for (int t = 0; t < T; t++) {
                memset(dq + base + t * rs, 0, sizeof(float) * HS);
                memset(dk + base + t * rs, 0, sizeof(float) * HS);
                memset(dv + base + t * rs, 0, sizeof(float) * HS);
            }
            for (int t = 0; t < T; t++) {
                const float *qt = q + base + t * rs, *dot = dO + base + t * rs;
                float L = lse[((size_t)b * H + h) * T + t], D = dot64(dot, o + base + t * rs);
                float *dqt = dq + base + t * rs;
                for (int j = 0; j <= t; j++) {
                    const float *kj = k + base + j * rs, *vj = v + base + j * rs;
                    float p = expf(dot64(qt, kj) * scale - L);
                    float ds = p * (dot64(dot, vj) - D) * scale;
                    float *dkj = dk + base + j * rs, *dvj = dv + base + j * rs;
                    for (int i = 0; i < HS; i++) {
                        dqt[i] += ds * kj[i];
                        dkj[i] += ds * qt[i];
                        dvj[i] += p * dot[i];
                    }
                }
            }
        }
}
