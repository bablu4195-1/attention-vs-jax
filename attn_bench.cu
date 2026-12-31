/*
 * attn_bench.cu - hand-written causal self-attention (forward and backward)
 * for one GPU, built as a small shared library so Python can time it against
 * JAX in the same process, on the same inputs.
 *
 * Shapes: q, k, v, dO, o, dq, dk, dv are fp16, laid out (B, T, H, 64) like
 * jax.nn.dot_product_attention's (batch, seq, heads, head_dim). Head size 64,
 * T a multiple of 64, causal mask, scale 1/sqrt(64).
 *
 * Two versions:
 *   v1  the WMMA flash kernels from gpt_flash.cu / gpt_fast.cu, changed only to
 *       read separate q, k, v arrays (two-pass forward, dQ by atomicAdd).
 *   v2  new: raw mma.sync.m16n8k8 tensor-core instructions with ldmatrix, the
 *       FlashAttention-2 layout. The score tile never leaves registers: the
 *       accumulator layout of one product is the input layout of the next, so
 *       P = softmax(S) goes straight into P V. Single pass, online softmax,
 *       heaviest query blocks launched first. Backward per 64-key block walks
 *       the query tiles, keeps dK and dV in registers and adds dQ with
 *       atomicAdd, as FlashAttention-2 does.
 *   v4  v2's forward, backward split into a dK/dV kernel and a dQ kernel (no
 *       atomics, no fp32 dQ buffer, half the shared memory per block).
 *   v5  v4 with the two backward kernels on two CUDA streams, so they overlap.
 *
 * Modes: 0 forward, 1 forward + backward, 2 backward only (after a forward).
 *
 * Build (Kaggle):  nvcc -O3 -arch=sm_75 -shared -Xcompiler -fPIC attn_bench.cu -o libattn.so
 */
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
using namespace nvcuda;

static char g_err[512] = "";
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    snprintf(g_err, sizeof g_err, "%s at %s:%d", cudaGetErrorString(e_), __FILE__, __LINE__); return -1; } } while (0)

/* ======================= v2: mma.sync + ldmatrix ======================== */
#define LDS 72   /* halves per shared-memory row of a 64-wide tile (padding avoids bank conflicts) */

__device__ __forceinline__ unsigned smem_u32(const void *p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(unsigned &r0, unsigned &r1, unsigned &r2, unsigned &r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(unsigned &r0, unsigned &r1, unsigned &r2, unsigned &r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
/* c (16x8 fp32) += a (16x8 fp16) b (8x8 fp16). Fragment layout, g = lane/4, t = lane%4:
 * a0 = A[g][2t..2t+1], a1 = A[g+8][2t..2t+1]; b = B[2t..2t+1][g];
 * c[0..1] = C[g][2t..2t+1], c[2..3] = C[g+8][2t..2t+1]. */
__device__ __forceinline__ void mma8(float *c, unsigned a0, unsigned a1, unsigned b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
}
__device__ __forceinline__ unsigned pack2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<unsigned *>(&h);
}
/* 64 rows x 64 halves from global (rows rs halves apart) into shared rows of LDS */
__device__ __forceinline__ void load_tile(__half *dst, const __half *src, size_t rs) {
#pragma unroll
    for (int i = threadIdx.x; i < 512; i += 128) {
        int r = i >> 3, c = (i & 7) * 8;
        *(int4 *)(dst + r * LDS + c) = *(const int4 *)(src + (size_t)r * rs + c);
    }
}

/* Forward. grid (B*H, T/64), 128 threads; warp w owns query rows 16w..16w+15 of the block.
 * L = log2-domain logsumexp of the scaled scores, (B*H, T), for the backward pass. */
__global__ void __launch_bounds__(128) fwd2_kernel(const __half *__restrict__ Q, const __half *__restrict__ K,
                                                   const __half *__restrict__ V, __half *__restrict__ O,
                                                   float *__restrict__ L, int T, int H, float sl2) {
    __shared__ __align__(16) __half Qs[64 * LDS];
    __shared__ __align__(16) __half Ks[64 * LDS];
    __shared__ __align__(16) __half Vs[64 * LDS];
    const int bh = blockIdx.x, b = bh / H, h = bh % H;
    const int nq = T >> 6, qb = nq - 1 - blockIdx.y;          /* heaviest (last) query blocks first */
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int mi = lane >> 3, r8 = lane & 7;
    const size_t rs = (size_t)H * 64, base = ((size_t)b * T * H + h) * 64;

    load_tile(Qs, Q + base + (size_t)qb * 64 * rs, rs);
    __syncthreads();
    unsigned qf[8][2];
#pragma unroll
    for (int kk = 0; kk < 8; kk += 2)
        ldsm4(qf[kk][0], qf[kk][1], qf[kk + 1][0], qf[kk + 1][1],
              smem_u32(Qs + (warp * 16 + (mi & 1) * 8 + r8) * LDS + (kk + (mi >> 1)) * 8));
    float o[8][4];
#pragma unroll
    for (int n = 0; n < 8; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;
    const int qr0 = qb * 64 + warp * 16 + g, qr1 = qr0 + 8;

    for (int kb = 0; kb <= qb; kb++) {
        __syncthreads();
        load_tile(Ks, K + base + (size_t)kb * 64 * rs, rs);
        load_tile(Vs, V + base + (size_t)kb * 64 * rs, rs);
        __syncthreads();
        float s[8][4];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 8; kk += 4) {
                unsigned b0, b1, b2, b3;
                ldsm4(b0, b1, b2, b3, smem_u32(Ks + (8 * j + r8) * LDS + (kk + mi) * 8));
                mma8(s[j], qf[kk][0], qf[kk][1], b0);
                mma8(s[j], qf[kk + 1][0], qf[kk + 1][1], b1);
                mma8(s[j], qf[kk + 2][0], qf[kk + 2][1], b2);
                mma8(s[j], qf[kk + 3][0], qf[kk + 3][1], b3);
            }
        }
        const bool diag = (kb == qb);
        float mx0 = m0, mx1 = m1;
#pragma unroll
        for (int j = 0; j < 8; j++) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                float x = s[j][i] * sl2;
                if (diag) {
                    int key = kb * 64 + 8 * j + 2 * t4 + (i & 1);
                    if (key > (i < 2 ? qr0 : qr1)) x = -1e30f;
                }
                s[j][i] = x;
            }
            mx0 = fmaxf(mx0, fmaxf(s[j][0], s[j][1]));
            mx1 = fmaxf(mx1, fmaxf(s[j][2], s[j][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float a0 = exp2f(m0 - mx0), a1 = exp2f(m1 - mx1);
        m0 = mx0; m1 = mx1;
        l0 *= a0; l1 *= a1;
#pragma unroll
        for (int n = 0; n < 8; n++) { o[n][0] *= a0; o[n][1] *= a0; o[n][2] *= a1; o[n][3] *= a1; }
        unsigned pf[8][2];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float p0 = exp2f(s[j][0] - m0), p1 = exp2f(s[j][1] - m0);
            float p2 = exp2f(s[j][2] - m1), p3 = exp2f(s[j][3] - m1);
            l0 += p0 + p1; l1 += p2 + p3;
            pf[j][0] = pack2(p0, p1);
            pf[j][1] = pack2(p2, p3);
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
#pragma unroll
            for (int n = 0; n < 8; n += 4) {
                unsigned b0, b1, b2, b3;
                ldsm4t(b0, b1, b2, b3, smem_u32(Vs + (8 * j + r8) * LDS + (n + mi) * 8));
                mma8(o[n], pf[j][0], pf[j][1], b0);
                mma8(o[n + 1], pf[j][0], pf[j][1], b1);
                mma8(o[n + 2], pf[j][0], pf[j][1], b2);
                mma8(o[n + 3], pf[j][0], pf[j][1], b3);
            }
        }
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float i0 = 1.0f / l0, i1 = 1.0f / l1;
    __half *O0 = O + base + (size_t)qr0 * rs, *O1 = O + base + (size_t)qr1 * rs;
#pragma unroll
    for (int n = 0; n < 8; n++) {
        *(__half2 *)(O0 + 8 * n + 2 * t4) = __floats2half2_rn(o[n][0] * i0, o[n][1] * i0);
        *(__half2 *)(O1 + 8 * n + 2 * t4) = __floats2half2_rn(o[n][2] * i1, o[n][3] * i1);
    }
    if (t4 == 0) {
        L[(size_t)bh * T + qr0] = m0 + log2f(l0);
        L[(size_t)bh * T + qr1] = m1 + log2f(l1);
    }
}

/* D[bh, t] = sum_d dO * O (one warp per row), the softmax-backward correction */
__global__ void d_kernel(const __half *__restrict__ dO, const __half *__restrict__ O, float *__restrict__ D,
                         int T, int H, int rows) {
    int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;                                   /* row = (b*T + t)*H + h */
    int h = row % H, t = (row / H) % T, b = row / (H * T);
    __half2 x = ((const __half2 *)(dO + (size_t)row * 64))[lane];
    __half2 y = ((const __half2 *)(O + (size_t)row * 64))[lane];
    float2 xf = __half22float2(x), yf = __half22float2(y);
    float s = xf.x * yf.x + xf.y * yf.y;
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) D[((size_t)b * H + h) * T + t] = s;
}

/* Backward. grid (B*H, T/64), 128 threads; the block owns 64 keys (warp w keys 16w..16w+15)
 * and walks the query tiles at or after them. dQa (fp32, same layout as q) must be zeroed. */
__global__ void __launch_bounds__(128) bwd2_kernel(const __half *__restrict__ Q, const __half *__restrict__ K,
                                                   const __half *__restrict__ V, const __half *__restrict__ dO,
                                                   const float *__restrict__ L, const float *__restrict__ D,
                                                   float *__restrict__ dQa, __half *__restrict__ dK,
                                                   __half *__restrict__ dV, int T, int H, float sl2, float scale) {
    __shared__ __align__(16) __half Ks[64 * LDS];
    __shared__ __align__(16) __half Qs[64 * LDS];
    __shared__ __align__(16) __half dOs[64 * LDS];
    __shared__ __align__(16) __half dSt[64 * LDS];
    __shared__ float Ls[64], Ds[64];
    const int bh = blockIdx.x, b = bh / H, h = bh % H, kb = blockIdx.y, nq = T >> 6;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int mi = lane >> 3, r8 = lane & 7;
    const size_t rs = (size_t)H * 64, base = ((size_t)b * T * H + h) * 64;

    load_tile(Ks, K + base + (size_t)kb * 64 * rs, rs);
    load_tile(Qs, V + base + (size_t)kb * 64 * rs, rs);        /* V block, borrowed buffer */
    __syncthreads();
    unsigned kf[8][2], vf[8][2];
#pragma unroll
    for (int kk = 0; kk < 8; kk += 2) {
        unsigned off = ((warp * 16 + (mi & 1) * 8 + r8) * LDS + (kk + (mi >> 1)) * 8) * 2;
        ldsm4(kf[kk][0], kf[kk][1], kf[kk + 1][0], kf[kk + 1][1], smem_u32(Ks) + off);
        ldsm4(vf[kk][0], vf[kk][1], vf[kk + 1][0], vf[kk + 1][1], smem_u32(Qs) + off);
    }
    float dk[8][4], dv[8][4];
#pragma unroll
    for (int n = 0; n < 8; n++)
#pragma unroll
        for (int i = 0; i < 4; i++) dk[n][i] = dv[n][i] = 0.0f;
    const int key0 = kb * 64 + warp * 16 + g, key1 = key0 + 8;

    for (int qt = kb; qt < nq; qt++) {
        __syncthreads();
        load_tile(Qs, Q + base + (size_t)qt * 64 * rs, rs);
        load_tile(dOs, dO + base + (size_t)qt * 64 * rs, rs);
        if (threadIdx.x < 64) {
            Ls[threadIdx.x] = L[(size_t)bh * T + qt * 64 + threadIdx.x];
            Ds[threadIdx.x] = D[(size_t)bh * T + qt * 64 + threadIdx.x];
        }
        __syncthreads();
        /* S^T = K_w Q^T and dP^T = V_w dO^T: 16 keys x 64 queries each */
        float st[8][4], dp[8][4];
#pragma unroll
        for (int j = 0; j < 8; j++) {
#pragma unroll
            for (int i = 0; i < 4; i++) st[j][i] = dp[j][i] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 8; kk += 4) {
                unsigned off = ((8 * j + r8) * LDS + (kk + mi) * 8) * 2;
                unsigned b0, b1, b2, b3;
                ldsm4(b0, b1, b2, b3, smem_u32(Qs) + off);
                mma8(st[j], kf[kk][0], kf[kk][1], b0);
                mma8(st[j], kf[kk + 1][0], kf[kk + 1][1], b1);
                mma8(st[j], kf[kk + 2][0], kf[kk + 2][1], b2);
                mma8(st[j], kf[kk + 3][0], kf[kk + 3][1], b3);
                ldsm4(b0, b1, b2, b3, smem_u32(dOs) + off);
                mma8(dp[j], vf[kk][0], vf[kk][1], b0);
                mma8(dp[j], vf[kk + 1][0], vf[kk + 1][1], b1);
                mma8(dp[j], vf[kk + 2][0], vf[kk + 2][1], b2);
                mma8(dp[j], vf[kk + 3][0], vf[kk + 3][1], b3);
            }
        }
        const bool diag = (qt == kb);
        unsigned pf[8][2], sf[8][2];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float p[4], d[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                int col = 8 * j + 2 * t4 + (i & 1);
                float pv = exp2f(st[j][i] * sl2 - Ls[col]);
                if (diag && (i < 2 ? key0 : key1) > qt * 64 + col) pv = 0.0f;
                p[i] = pv;
                d[i] = pv * (dp[j][i] - Ds[col]);
            }
            pf[j][0] = pack2(p[0], p[1]); pf[j][1] = pack2(p[2], p[3]);
            sf[j][0] = pack2(d[0], d[1]); sf[j][1] = pack2(d[2], d[3]);
            *(unsigned *)(dSt + (warp * 16 + g) * LDS + 8 * j + 2 * t4) = sf[j][0];
            *(unsigned *)(dSt + (warp * 16 + g + 8) * LDS + 8 * j + 2 * t4) = sf[j][1];
        }
        /* dV_w += P^T dO,  dK_w += dS^T Q */
#pragma unroll
        for (int j = 0; j < 8; j++) {
#pragma unroll
            for (int n = 0; n < 8; n += 4) {
                unsigned off = ((8 * j + r8) * LDS + (n + mi) * 8) * 2;
                unsigned b0, b1, b2, b3;
                ldsm4t(b0, b1, b2, b3, smem_u32(dOs) + off);
                mma8(dv[n], pf[j][0], pf[j][1], b0);
                mma8(dv[n + 1], pf[j][0], pf[j][1], b1);
                mma8(dv[n + 2], pf[j][0], pf[j][1], b2);
                mma8(dv[n + 3], pf[j][0], pf[j][1], b3);
                ldsm4t(b0, b1, b2, b3, smem_u32(Qs) + off);
                mma8(dk[n], sf[j][0], sf[j][1], b0);
                mma8(dk[n + 1], sf[j][0], sf[j][1], b1);
                mma8(dk[n + 2], sf[j][0], sf[j][1], b2);
                mma8(dk[n + 3], sf[j][0], sf[j][1], b3);
            }
        }
        __syncthreads();                                       /* all 64 keys of dS^T are in dSt */
        /* dQ rows 16w..16w+15 of this tile += dS (16 x 64 keys) K_block (64 x 64) */
        float dq[8][4];
#pragma unroll
        for (int n = 0; n < 8; n++) dq[n][0] = dq[n][1] = dq[n][2] = dq[n][3] = 0.0f;
#pragma unroll
        for (int kk = 0; kk < 8; kk += 2) {
            unsigned a0, a1, a2, a3;
            ldsm4t(a0, a1, a2, a3, smem_u32(dSt + (8 * (kk + (mi >> 1)) + r8) * LDS + warp * 16 + (mi & 1) * 8));
#pragma unroll
            for (int n = 0; n < 8; n += 4) {
                unsigned b0, b1, b2, b3;
                ldsm4t(b0, b1, b2, b3, smem_u32(Ks + (8 * kk + r8) * LDS + (n + mi) * 8));
                mma8(dq[n], a0, a1, b0);
                mma8(dq[n + 1], a0, a1, b1);
                mma8(dq[n + 2], a0, a1, b2);
                mma8(dq[n + 3], a0, a1, b3);
                ldsm4t(b0, b1, b2, b3, smem_u32(Ks + (8 * (kk + 1) + r8) * LDS + (n + mi) * 8));
                mma8(dq[n], a2, a3, b0);
                mma8(dq[n + 1], a2, a3, b1);
                mma8(dq[n + 2], a2, a3, b2);
                mma8(dq[n + 3], a2, a3, b3);
            }
        }
        float *q0 = dQa + base + (size_t)(qt * 64 + warp * 16 + g) * rs, *q1 = q0 + 8 * rs;
#pragma unroll
        for (int n = 0; n < 8; n++) {
            atomicAdd(q0 + 8 * n + 2 * t4, dq[n][0] * scale);
            atomicAdd(q0 + 8 * n + 2 * t4 + 1, dq[n][1] * scale);
            atomicAdd(q1 + 8 * n + 2 * t4, dq[n][2] * scale);
            atomicAdd(q1 + 8 * n + 2 * t4 + 1, dq[n][3] * scale);
        }
    }
    __half *k0p = dK + base + (size_t)key0 * rs, *k1p = dK + base + (size_t)key1 * rs;
    __half *v0p = dV + base + (size_t)key0 * rs, *v1p = dV + base + (size_t)key1 * rs;
#pragma unroll
    for (int n = 0; n < 8; n++) {
        *(__half2 *)(k0p + 8 * n + 2 * t4) = __floats2half2_rn(dk[n][0] * scale, dk[n][1] * scale);
        *(__half2 *)(k1p + 8 * n + 2 * t4) = __floats2half2_rn(dk[n][2] * scale, dk[n][3] * scale);
        *(__half2 *)(v0p + 8 * n + 2 * t4) = __floats2half2_rn(dv[n][0], dv[n][1]);
        *(__half2 *)(v1p + 8 * n + 2 * t4) = __floats2half2_rn(dv[n][2], dv[n][3]);
    }
}
/* ============ v4: backward split in two kernels, no atomics ============
 * dkv4: per 64-key block, walks the query tiles and keeps dK, dV in registers
 *       (the same math as bwd2 without the dQ part, so 19 KB of shared memory
 *       instead of 37 KB and two blocks per SM instead of one).
 * dq4:  per 64-query block, walks the key tiles like the forward pass:
 *       S = Q K^T, P = exp2(S - L), dP = dO V^T, dS = P (dP - D), dQ += dS K.
 *       dS comes straight out of the accumulators in the layout the next
 *       product wants, so it never touches shared memory, and dQ is written
 *       once in fp16 (no fp32 buffer, no memset, no conversion pass).
 * Recomputing S and dP costs two extra products per tile (7 instead of 5),
 * traded for no atomics, no dS round trip through shared memory and better
 * occupancy. v5 = the same two kernels on two streams so they overlap. */
__global__ void __launch_bounds__(128) dkv4_kernel(const __half *__restrict__ Q, const __half *__restrict__ K,
                                                   const __half *__restrict__ V, const __half *__restrict__ dO,
                                                   const float *__restrict__ L, const float *__restrict__ D,
                                                   __half *__restrict__ dK, __half *__restrict__ dV,
                                                   int T, int H, float sl2, float scale) {
    __shared__ __align__(16) __half Qs[64 * LDS];
    __shared__ __align__(16) __half dOs[64 * LDS];
    __shared__ float Ls[64], Ds[64];
    const int bh = blockIdx.x, b = bh / H, h = bh % H, kb = blockIdx.y, nq = T >> 6;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int mi = lane >> 3, r8 = lane & 7;
    const size_t rs = (size_t)H * 64, base = ((size_t)b * T * H + h) * 64;

    load_tile(Qs, K + base + (size_t)kb * 64 * rs, rs);        /* K and V blocks, borrowed buffers */
    load_tile(dOs, V + base + (size_t)kb * 64 * rs, rs);
    __syncthreads();
    unsigned kf[8][2], vf[8][2];
#pragma unroll
    for (int kk = 0; kk < 8; kk += 2) {
        unsigned off = ((warp * 16 + (mi & 1) * 8 + r8) * LDS + (kk + (mi >> 1)) * 8) * 2;
        ldsm4(kf[kk][0], kf[kk][1], kf[kk + 1][0], kf[kk + 1][1], smem_u32(Qs) + off);
        ldsm4(vf[kk][0], vf[kk][1], vf[kk + 1][0], vf[kk + 1][1], smem_u32(dOs) + off);
    }
    float dk[8][4], dv[8][4];
#pragma unroll
    for (int n = 0; n < 8; n++)
#pragma unroll
        for (int i = 0; i < 4; i++) dk[n][i] = dv[n][i] = 0.0f;
    const int key0 = kb * 64 + warp * 16 + g, key1 = key0 + 8;

    for (int qt = kb; qt < nq; qt++) {
        __syncthreads();
        load_tile(Qs, Q + base + (size_t)qt * 64 * rs, rs);
        load_tile(dOs, dO + base + (size_t)qt * 64 * rs, rs);
        if (threadIdx.x < 64) {
            Ls[threadIdx.x] = L[(size_t)bh * T + qt * 64 + threadIdx.x];
            Ds[threadIdx.x] = D[(size_t)bh * T + qt * 64 + threadIdx.x];
        }
        __syncthreads();
        float st[8][4], dp[8][4];
#pragma unroll
        for (int j = 0; j < 8; j++) {
#pragma unroll
            for (int i = 0; i < 4; i++) st[j][i] = dp[j][i] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 8; kk += 4) {
                unsigned off = ((8 * j + r8) * LDS + (kk + mi) * 8) * 2;
                unsigned b0, b1, b2, b3;
                ldsm4(b0, b1, b2, b3, smem_u32(Qs) + off);
                mma8(st[j], kf[kk][0], kf[kk][1], b0);
                mma8(st[j], kf[kk + 1][0], kf[kk + 1][1], b1);
                mma8(st[j], kf[kk + 2][0], kf[kk + 2][1], b2);
                mma8(st[j], kf[kk + 3][0], kf[kk + 3][1], b3);
                ldsm4(b0, b1, b2, b3, smem_u32(dOs) + off);
                mma8(dp[j], vf[kk][0], vf[kk][1], b0);
                mma8(dp[j], vf[kk + 1][0], vf[kk + 1][1], b1);
                mma8(dp[j], vf[kk + 2][0], vf[kk + 2][1], b2);
                mma8(dp[j], vf[kk + 3][0], vf[kk + 3][1], b3);
            }
        }
        const bool diag = (qt == kb);
        unsigned pf[8][2], sf[8][2];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float p[4], d[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                int col = 8 * j + 2 * t4 + (i & 1);
                float pv = exp2f(st[j][i] * sl2 - Ls[col]);
                if (diag && (i < 2 ? key0 : key1) > qt * 64 + col) pv = 0.0f;
                p[i] = pv;
                d[i] = pv * (dp[j][i] - Ds[col]);
            }
            pf[j][0] = pack2(p[0], p[1]); pf[j][1] = pack2(p[2], p[3]);
            sf[j][0] = pack2(d[0], d[1]); sf[j][1] = pack2(d[2], d[3]);
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
#pragma unroll
            for (int n = 0; n < 8; n += 4) {
                unsigned off = ((8 * j + r8) * LDS + (n + mi) * 8) * 2;
                unsigned b0, b1, b2, b3;
                ldsm4t(b0, b1, b2, b3, smem_u32(dOs) + off);
                mma8(dv[n], pf[j][0], pf[j][1], b0);
                mma8(dv[n + 1], pf[j][0], pf[j][1], b1);
                mma8(dv[n + 2], pf[j][0], pf[j][1], b2);
                mma8(dv[n + 3], pf[j][0], pf[j][1], b3);
                ldsm4t(b0, b1, b2, b3, smem_u32(Qs) + off);
                mma8(dk[n], sf[j][0], sf[j][1], b0);
                mma8(dk[n + 1], sf[j][0], sf[j][1], b1);
                mma8(dk[n + 2], sf[j][0], sf[j][1], b2);
                mma8(dk[n + 3], sf[j][0], sf[j][1], b3);
            }
        }
    }
    __half *k0p = dK + base + (size_t)key0 * rs, *k1p = dK + base + (size_t)key1 * rs;
    __half *v0p = dV + base + (size_t)key0 * rs, *v1p = dV + base + (size_t)key1 * rs;
#pragma unroll
    for (int n = 0; n < 8; n++) {
        *(__half2 *)(k0p + 8 * n + 2 * t4) = __floats2half2_rn(dk[n][0] * scale, dk[n][1] * scale);
        *(__half2 *)(k1p + 8 * n + 2 * t4) = __floats2half2_rn(dk[n][2] * scale, dk[n][3] * scale);
        *(__half2 *)(v0p + 8 * n + 2 * t4) = __floats2half2_rn(dv[n][0], dv[n][1]);
        *(__half2 *)(v1p + 8 * n + 2 * t4) = __floats2half2_rn(dv[n][2], dv[n][3]);
    }
}
/* dQ. grid (B*H, T/64), heaviest query blocks first; warp w owns query rows 16w..16w+15. */
__global__ void __launch_bounds__(128) dq4_kernel(const __half *__restrict__ Q, const __half *__restrict__ K,
                                                  const __half *__restrict__ V, const __half *__restrict__ dO,
                                                  const float *__restrict__ L, const float *__restrict__ D,
                                                  __half *__restrict__ dQ, int T, int H, float sl2, float scale) {
    __shared__ __align__(16) __half Ks[64 * LDS];
    __shared__ __align__(16) __half Vs[64 * LDS];
    const int bh = blockIdx.x, b = bh / H, h = bh % H;
    const int nq = T >> 6, qb = nq - 1 - blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int mi = lane >> 3, r8 = lane & 7;
    const size_t rs = (size_t)H * 64, base = ((size_t)b * T * H + h) * 64;

    load_tile(Ks, Q + base + (size_t)qb * 64 * rs, rs);        /* Q and dO tiles, borrowed buffers */
    load_tile(Vs, dO + base + (size_t)qb * 64 * rs, rs);
    __syncthreads();
    unsigned qf[8][2], of[8][2];
#pragma unroll
    for (int kk = 0; kk < 8; kk += 2) {
        unsigned off = ((warp * 16 + (mi & 1) * 8 + r8) * LDS + (kk + (mi >> 1)) * 8) * 2;
        ldsm4(qf[kk][0], qf[kk][1], qf[kk + 1][0], qf[kk + 1][1], smem_u32(Ks) + off);
        ldsm4(of[kk][0], of[kk][1], of[kk + 1][0], of[kk + 1][1], smem_u32(Vs) + off);
    }
    const int qr0 = qb * 64 + warp * 16 + g, qr1 = qr0 + 8;
    const float L0 = L[(size_t)bh * T + qr0], L1 = L[(size_t)bh * T + qr1];
    const float D0 = D[(size_t)bh * T + qr0], D1 = D[(size_t)bh * T + qr1];
    float dq[8][4];
#pragma unroll
    for (int n = 0; n < 8; n++) dq[n][0] = dq[n][1] = dq[n][2] = dq[n][3] = 0.0f;

    for (int kb = 0; kb <= qb; kb++) {
        __syncthreads();
        load_tile(Ks, K + base + (size_t)kb * 64 * rs, rs);
        load_tile(Vs, V + base + (size_t)kb * 64 * rs, rs);
        __syncthreads();
        float s[8][4], dp[8][4];
#pragma unroll
        for (int j = 0; j < 8; j++) {
#pragma unroll
            for (int i = 0; i < 4; i++) s[j][i] = dp[j][i] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 8; kk += 4) {
                unsigned off = ((8 * j + r8) * LDS + (kk + mi) * 8) * 2;
                unsigned b0, b1, b2, b3;
                ldsm4(b0, b1, b2, b3, smem_u32(Ks) + off);
                mma8(s[j], qf[kk][0], qf[kk][1], b0);
                mma8(s[j], qf[kk + 1][0], qf[kk + 1][1], b1);
                mma8(s[j], qf[kk + 2][0], qf[kk + 2][1], b2);
                mma8(s[j], qf[kk + 3][0], qf[kk + 3][1], b3);
                ldsm4(b0, b1, b2, b3, smem_u32(Vs) + off);
                mma8(dp[j], of[kk][0], of[kk][1], b0);
                mma8(dp[j], of[kk + 1][0], of[kk + 1][1], b1);
                mma8(dp[j], of[kk + 2][0], of[kk + 2][1], b2);
                mma8(dp[j], of[kk + 3][0], of[kk + 3][1], b3);
            }
        }
        const bool diag = (kb == qb);
        unsigned sf[8][2];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float d[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                int key = kb * 64 + 8 * j + 2 * t4 + (i & 1);
                float pv = exp2f(s[j][i] * sl2 - (i < 2 ? L0 : L1));
                if (diag && key > (i < 2 ? qr0 : qr1)) pv = 0.0f;
                d[i] = pv * (dp[j][i] - (i < 2 ? D0 : D1));
            }
            sf[j][0] = pack2(d[0], d[1]); sf[j][1] = pack2(d[2], d[3]);
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
#pragma unroll
            for (int n = 0; n < 8; n += 4) {
                unsigned b0, b1, b2, b3;
                ldsm4t(b0, b1, b2, b3, smem_u32(Ks + (8 * j + r8) * LDS + (n + mi) * 8));
                mma8(dq[n], sf[j][0], sf[j][1], b0);
                mma8(dq[n + 1], sf[j][0], sf[j][1], b1);
                mma8(dq[n + 2], sf[j][0], sf[j][1], b2);
                mma8(dq[n + 3], sf[j][0], sf[j][1], b3);
            }
        }
    }
    __half *Q0 = dQ + base + (size_t)qr0 * rs, *Q1 = dQ + base + (size_t)qr1 * rs;
#pragma unroll
    for (int n = 0; n < 8; n++) {
        *(__half2 *)(Q0 + 8 * n + 2 * t4) = __floats2half2_rn(dq[n][0] * scale, dq[n][1] * scale);
        *(__half2 *)(Q1 + 8 * n + 2 * t4) = __floats2half2_rn(dq[n][2] * scale, dq[n][3] * scale);
    }
}
/* fp32 -> fp16, 4 at a time */
__global__ void f2h_kernel(__half *dst, const float *src, size_t n4) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 v = ((const float4 *)src)[i];
    ((__half2 *)dst)[2 * i] = __floats2half2_rn(v.x, v.y);
    ((__half2 *)dst)[2 * i + 1] = __floats2half2_rn(v.z, v.w);
}

/* ============ v1: the WMMA kernels from gpt_flash.cu / gpt_fast.cu ============ */
#define FA_LDH 72
#define FA_LDF 68
#define FB_LDH 40
#define FB_LDF 36
typedef wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> FragA;
typedef wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> FragAT;
typedef wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> FragB;
typedef wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> FragBT;
typedef wmma::fragment<wmma::accumulator, 16, 16, 16, float> FragC;
__device__ float warp_max(float v) { for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o)); return v; }
__device__ float warp_sum(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); return v; }
__device__ void fa_load_rows(__half *dst, const __half *src, int rows, int ld) {
    for (int i = threadIdx.x; i < rows * 8; i += blockDim.x) {
        int r = i >> 3, c = (i & 7) * 8;
        *(int4 *)(dst + r * FA_LDH + c) = *(const int4 *)(src + (size_t)r * ld + c);
    }
}
__device__ void fa_scores(float *S, const FragA *qa, const __half *Ks) {
    for (int n = 0; n < 4; n++) {
        FragC acc;
        wmma::fill_fragment(acc, 0.0f);
        for (int kk = 0; kk < 4; kk++) {
            FragBT kb;
            wmma::load_matrix_sync(kb, Ks + n * 16 * FA_LDH + kk * 16, FA_LDH);
            wmma::mma_sync(acc, qa[kk], kb, acc);
        }
        wmma::store_matrix_sync(S + n * 16, acc, FA_LDF, wmma::mem_row_major);
    }
}
/* q, k, v, out16: (B, T, H*64) fp16, rows ld = C = H*64 apart; lse natural log (B*H, T) */
__global__ void __launch_bounds__(128) v1_forward_kernel(__half *out16, float *lse, const __half *q, const __half *k,
                                                         const __half *v, int NH, int T, float scale) {
    __shared__ __align__(32) __half Ks[64 * FA_LDH];
    __shared__ __align__(32) __half Vs[64 * FA_LDH];
    __shared__ __align__(32) float Sb[4][16 * FA_LDF];
    __shared__ __align__(32) __half Pb[4][16 * FA_LDH];
    int qb = blockIdx.x, bh = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int b = bh / NH, h = bh % NH, C = NH * 64, ld = C;
    const __half *qh = q + (size_t)b * T * ld + h * 64, *kh = k + (size_t)b * T * ld + h * 64,
                 *vh = v + (size_t)b * T * ld + h * 64;
    int q0 = qb * 64 + warp * 16;
    float *S = Sb[warp];
    __half *P = Pb[warp];
    FragA qa[4];
    for (int kk = 0; kk < 4; kk++) wmma::load_matrix_sync(qa[kk], qh + (size_t)q0 * ld + kk * 16, ld);
    float mrow[16], lrow[16];
#pragma unroll
    for (int r = 0; r < 16; r++) { mrow[r] = -1e30f; lrow[r] = 0.0f; }
    for (int kb = 0; kb <= qb; kb++) {
        __syncthreads();
        fa_load_rows(Ks, kh + (size_t)kb * 64 * ld, 64, ld);
        __syncthreads();
        fa_scores(S, qa, Ks);
        __syncwarp();
#pragma unroll
        for (int r = 0; r < 16; r++) {
            int qi = q0 + r, k0 = kb * 64 + lane;
            float s0 = k0 <= qi ? S[r * FA_LDF + lane] * scale : -1e30f;
            float s1 = k0 + 32 <= qi ? S[r * FA_LDF + lane + 32] * scale : -1e30f;
            float mn = fmaxf(mrow[r], warp_max(fmaxf(s0, s1)));
            float e = __expf(s0 - mn) + __expf(s1 - mn);
            lrow[r] = lrow[r] * __expf(mrow[r] - mn) + warp_sum(e);
            mrow[r] = mn;
        }
        __syncwarp();
    }
    FragC oacc[4];
    for (int n = 0; n < 4; n++) wmma::fill_fragment(oacc[n], 0.0f);
    for (int kb = 0; kb <= qb; kb++) {
        __syncthreads();
        fa_load_rows(Ks, kh + (size_t)kb * 64 * ld, 64, ld);
        fa_load_rows(Vs, vh + (size_t)kb * 64 * ld, 64, ld);
        __syncthreads();
        fa_scores(S, qa, Ks);
        __syncwarp();
#pragma unroll
        for (int r = 0; r < 16; r++) {
            int qi = q0 + r, k0 = kb * 64 + lane;
            float inv = 1.0f / lrow[r];
            float p0 = k0 <= qi ? __expf(S[r * FA_LDF + lane] * scale - mrow[r]) * inv : 0.0f;
            float p1 = k0 + 32 <= qi ? __expf(S[r * FA_LDF + lane + 32] * scale - mrow[r]) * inv : 0.0f;
            P[r * FA_LDH + lane] = __float2half(p0);
            P[r * FA_LDH + lane + 32] = __float2half(p1);
        }
        __syncwarp();
        for (int n = 0; n < 4; n++)
            for (int kk = 0; kk < 4; kk++) {
                FragA pa;
                FragB vb;
                wmma::load_matrix_sync(pa, P + kk * 16, FA_LDH);
                wmma::load_matrix_sync(vb, Vs + kk * 16 * FA_LDH + n * 16, FA_LDH);
                wmma::mma_sync(oacc[n], pa, vb, oacc[n]);
            }
        __syncwarp();
    }
    for (int n = 0; n < 4; n++) wmma::store_matrix_sync(S + n * 16, oacc[n], FA_LDF, wmma::mem_row_major);
    __syncwarp();
#pragma unroll
    for (int r = 0; r < 16; r++) {
        size_t oo = ((size_t)b * T + q0 + r) * C + h * 64;
        out16[oo + lane] = __float2half(S[r * FA_LDF + lane]);
        out16[oo + lane + 32] = __float2half(S[r * FA_LDF + lane + 32]);
        if (lane == 0) lse[(size_t)bh * T + q0 + r] = mrow[r] + logf(lrow[r]);
    }
}
/* dq accumulates in (B*H, T, 64) fp32; dk, dv written to (B, T, H*64) fp16 */
__global__ void __launch_bounds__(128) v1_backward_kernel(float *dq, __half *dkg, __half *dvg, const __half *q,
                                                          const __half *k, const __half *v, const __half *dy,
                                                          const float *lse, const float *D, int NH, int T,
                                                          float scale) {
    __shared__ __align__(32) __half Qs[32 * FA_LDH];
    __shared__ __align__(32) __half dOs[32 * FA_LDH];
    __shared__ __align__(32) float Sb[4][16 * FB_LDF];
    __shared__ __align__(32) __half Pb[4][16 * FB_LDH];
    __shared__ __align__(32) __half dSall[64 * FB_LDH];
    __shared__ float lse_s[32], D_s[32];
    int kb = blockIdx.x, bh = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    size_t base = (size_t)bh * T * 64;
    int b = bh / NH, h = bh % NH, C = NH * 64, ld = C;
    const __half *qg = q + (size_t)b * T * ld + h * 64, *kg = k + (size_t)b * T * ld + h * 64,
                 *vg = v + (size_t)b * T * ld + h * 64;
    const __half *dyg = dy + (size_t)b * T * C + h * 64;
    int k0 = kb * 64 + warp * 16;
    float *S = Sb[warp];
    __half *P = Pb[warp];
    FragA ka[4], va[4];
    for (int kk = 0; kk < 4; kk++) {
        wmma::load_matrix_sync(ka[kk], kg + (size_t)k0 * ld + kk * 16, ld);
        wmma::load_matrix_sync(va[kk], vg + (size_t)k0 * ld + kk * 16, ld);
    }
    FragC dkacc[4], dvacc[4];
    for (int n = 0; n < 4; n++) { wmma::fill_fragment(dkacc[n], 0.0f); wmma::fill_fragment(dvacc[n], 0.0f); }
    float pr[16];
    for (int qt = kb * 2; qt < T / 32; qt++) {
        int qs0 = qt * 32;
        __syncthreads();
        fa_load_rows(Qs, qg + (size_t)qs0 * ld, 32, ld);
        fa_load_rows(dOs, dyg + (size_t)qs0 * C, 32, C);
        if (threadIdx.x < 32) {
            lse_s[threadIdx.x] = lse[(size_t)bh * T + qs0 + threadIdx.x];
            D_s[threadIdx.x] = D[(size_t)bh * T + qs0 + threadIdx.x];
        }
        __syncthreads();
        for (int n = 0; n < 2; n++) {
            FragC acc;
            wmma::fill_fragment(acc, 0.0f);
            for (int kk = 0; kk < 4; kk++) {
                FragBT qb;
                wmma::load_matrix_sync(qb, Qs + n * 16 * FA_LDH + kk * 16, FA_LDH);
                wmma::mma_sync(acc, ka[kk], qb, acc);
            }
            wmma::store_matrix_sync(S + n * 16, acc, FB_LDF, wmma::mem_row_major);
        }
        __syncwarp();
#pragma unroll
        for (int r = 0; r < 16; r++) {
            float p = (k0 + r <= qs0 + lane) ? __expf(S[r * FB_LDF + lane] * scale - lse_s[lane]) : 0.0f;
            pr[r] = p;
            P[r * FB_LDH + lane] = __float2half(p);
        }
        __syncwarp();
        for (int n = 0; n < 2; n++) {
            FragC acc;
            wmma::fill_fragment(acc, 0.0f);
            for (int kk = 0; kk < 4; kk++) {
                FragBT ob;
                wmma::load_matrix_sync(ob, dOs + n * 16 * FA_LDH + kk * 16, FA_LDH);
                wmma::mma_sync(acc, va[kk], ob, acc);
            }
            wmma::store_matrix_sync(S + n * 16, acc, FB_LDF, wmma::mem_row_major);
        }
        __syncwarp();
#pragma unroll
        for (int r = 0; r < 16; r++)
            dSall[(warp * 16 + r) * FB_LDH + lane] = __float2half(pr[r] * (S[r * FB_LDF + lane] - D_s[lane]));
        __syncwarp();
        for (int n = 0; n < 4; n++)
            for (int kk = 0; kk < 2; kk++) {
                FragA a;
                FragB bb;
                wmma::load_matrix_sync(a, P + kk * 16, FB_LDH);
                wmma::load_matrix_sync(bb, dOs + kk * 16 * FA_LDH + n * 16, FA_LDH);
                wmma::mma_sync(dvacc[n], a, bb, dvacc[n]);
                wmma::load_matrix_sync(a, dSall + warp * 16 * FB_LDH + kk * 16, FB_LDH);
                wmma::load_matrix_sync(bb, Qs + kk * 16 * FA_LDH + n * 16, FA_LDH);
                wmma::mma_sync(dkacc[n], a, bb, dkacc[n]);
            }
        __syncthreads();
        for (int j = 0; j < 2; j++) {
            int mq = warp >> 1, nd = (warp & 1) * 2 + j;
            FragC acc;
            wmma::fill_fragment(acc, 0.0f);
            for (int kk = 0; kk < 4; kk++) {
                FragAT a;
                FragB bb;
                wmma::load_matrix_sync(a, dSall + kk * 16 * FB_LDH + mq * 16, FB_LDH);
                wmma::load_matrix_sync(bb, kg + (size_t)(kb * 64 + kk * 16) * ld + nd * 16, ld);
                wmma::mma_sync(acc, a, bb, acc);
            }
            wmma::store_matrix_sync(S, acc, FB_LDF, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                int r = e >> 4, c = e & 15;
                atomicAdd(dq + base + (size_t)(qs0 + mq * 16 + r) * 64 + nd * 16 + c, S[r * FB_LDF + c] * scale);
            }
            __syncwarp();
        }
    }
#pragma unroll
    for (int n = 0; n < 4; n++) {
        for (int i = 0; i < dkacc[n].num_elements; i++) dkacc[n].x[i] *= scale;
        wmma::store_matrix_sync(S, dkacc[n], FB_LDF, wmma::mem_row_major);
        wmma::store_matrix_sync(S + 16, dvacc[n], FB_LDF, wmma::mem_row_major);
        __syncwarp();
        for (int e = lane; e < 512; e += 32) {
            int r = e >> 5, c = e & 31;
            __half *dst = (c < 16) ? dkg : dvg;
            dst[((size_t)b * T + k0 + r) * C + h * 64 + n * 16 + (c & 15)] = __float2half(S[r * FB_LDF + c]);
        }
        __syncwarp();
    }
}
__global__ void v1_D_kernel(float *D, const __half *dy, const __half *y, int B, int T, int NH) {
    int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= B * NH * T) return;
    int t = row % T, bh = row / T, b = bh / NH, h = bh % NH, C = NH * 64;
    size_t o = ((size_t)b * T + t) * C + h * 64;
    float s = __half2float(dy[o + lane]) * __half2float(y[o + lane]) +
              __half2float(dy[o + lane + 32]) * __half2float(y[o + lane + 32]);
    s = warp_sum(s);
    if (lane == 0) D[row] = s;
}
__global__ void v1_dq_kernel(__half *dqh, const float *dq, int B, int T, int NH) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)B * NH * T * 64) return;
    int i = idx % 64, t = (idx / 64) % T, bh = idx / (64 * T), b = bh / NH, h = bh % NH;
    dqh[((size_t)b * T + t) * NH * 64 + h * 64 + i] = __float2half(dq[idx]);
}

/* =============================== host side =============================== */
static int gB, gT, gH;
static size_t gN;                                  /* elements per (B, T, H, 64) tensor */
static __half *dq_, *dk_, *dv_, *q_, *k_, *v_, *do_, *o_;
static float *L_, *D_, *dqa_;
static cudaEvent_t e0, e1, ev_a, ev_b;
static cudaStream_t s1;

extern "C" const char *attn_error(void) { return g_err; }
extern "C" void attn_free(void) {
    void *ps[] = {dq_, dk_, dv_, q_, k_, v_, do_, o_, L_, D_, dqa_};
    for (void *p : ps) if (p) cudaFree(p);
    dq_ = dk_ = dv_ = q_ = k_ = v_ = do_ = o_ = NULL;
    L_ = D_ = dqa_ = NULL;
}
extern "C" int attn_init(int B, int T, int H) {
    attn_free();
    if (T % 64) { snprintf(g_err, sizeof g_err, "T must be a multiple of 64"); return -1; }
    gB = B; gT = T; gH = H;
    gN = (size_t)B * T * H * 64;
    __half **hs[] = {&dq_, &dk_, &dv_, &q_, &k_, &v_, &do_, &o_};
    for (__half **p : hs) CK(cudaMalloc(p, gN * sizeof(__half)));
    CK(cudaMalloc(&L_, (size_t)B * H * T * sizeof(float)));
    CK(cudaMalloc(&D_, (size_t)B * H * T * sizeof(float)));
    CK(cudaMalloc(&dqa_, gN * sizeof(float)));
    if (!e0) { CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        CK(cudaEventCreateWithFlags(&ev_a, cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&ev_b, cudaEventDisableTiming));
        CK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking)); }
    return 0;
}
extern "C" int attn_upload(const void *q, const void *k, const void *v, const void *dO) {
    CK(cudaMemcpy(q_, q, gN * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(k_, k, gN * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(v_, v, gN * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(do_, dO, gN * 2, cudaMemcpyHostToDevice));
    return 0;
}
extern "C" int attn_download(void *o, void *dq, void *dk, void *dv) {
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(o, o_, gN * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(dq, dq_, gN * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(dk, dk_, gN * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(dv, dv_, gN * 2, cudaMemcpyDeviceToHost));
    return 0;
}
/* one forward (mode 0) or forward + backward (mode 1) with version ver (1 or 2), async */
static void run_once(int ver, int mode) {
    int B = gB, T = gT, H = gH, BH = B * H, nq = T / 64;
    float scale = 0.125f, sl2 = 0.125f * 1.4426950408889634f;
    bool fwd = (mode != 2), bwd = (mode != 0);
    if (ver >= 2) {
        if (fwd) fwd2_kernel<<<dim3(BH, nq), 128>>>(q_, k_, v_, o_, L_, T, H, sl2);
        if (!bwd) return;
        d_kernel<<<(unsigned)((size_t)B * T * H + 7) / 8, 256>>>(do_, o_, D_, T, H, B * T * H);
        if (ver == 2) {
            cudaMemsetAsync(dqa_, 0, gN * sizeof(float));
            bwd2_kernel<<<dim3(BH, nq), 128>>>(q_, k_, v_, do_, L_, D_, dqa_, dk_, dv_, T, H, sl2, scale);
            f2h_kernel<<<(unsigned)((gN / 4 + 255) / 256), 256>>>(dq_, dqa_, gN / 4);
        } else if (ver == 4) {
            dkv4_kernel<<<dim3(BH, nq), 128>>>(q_, k_, v_, do_, L_, D_, dk_, dv_, T, H, sl2, scale);
            dq4_kernel<<<dim3(BH, nq), 128>>>(q_, k_, v_, do_, L_, D_, dq_, T, H, sl2, scale);
        } else {                                    /* v5: dQ on a second stream, overlapping dK/dV */
            cudaEventRecord(ev_a, 0);
            cudaStreamWaitEvent(s1, ev_a, 0);
            dq4_kernel<<<dim3(BH, nq), 128, 0, s1>>>(q_, k_, v_, do_, L_, D_, dq_, T, H, sl2, scale);
            dkv4_kernel<<<dim3(BH, nq), 128>>>(q_, k_, v_, do_, L_, D_, dk_, dv_, T, H, sl2, scale);
            cudaEventRecord(ev_b, s1);
            cudaStreamWaitEvent(0, ev_b, 0);
        }
    } else {
        if (fwd) v1_forward_kernel<<<dim3(nq, BH), 128>>>(o_, L_, q_, k_, v_, H, T, scale);
        if (!bwd) return;
        v1_D_kernel<<<(unsigned)((size_t)BH * T + 7) / 8, 256>>>(D_, do_, o_, B, T, H);
        cudaMemsetAsync(dqa_, 0, gN * sizeof(float));
        v1_backward_kernel<<<dim3(nq, BH), 128>>>(dqa_, dk_, dv_, q_, k_, v_, do_, L_, D_, H, T, scale);
        v1_dq_kernel<<<(unsigned)((gN + 255) / 256), 256>>>(dq_, dqa_, B, T, H);
    }
}
extern "C" int attn_run(int ver, int mode, int iters) {
    for (int i = 0; i < iters; i++) run_once(ver, mode);
    CK(cudaGetLastError());
    return 0;
}
extern "C" int attn_sync(void) { CK(cudaDeviceSynchronize()); return 0; }
/* milliseconds per call, timed with CUDA events over iters back-to-back calls */
extern "C" float attn_time(int ver, int mode, int iters) {
    run_once(ver, mode);
    if (cudaDeviceSynchronize() != cudaSuccess) return -1.0f;
    cudaEventRecord(e0);
    for (int i = 0; i < iters; i++) run_once(ver, mode);
    cudaEventRecord(e1);
    if (cudaEventSynchronize(e1) != cudaSuccess) return -1.0f;
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    return ms / iters;
}
