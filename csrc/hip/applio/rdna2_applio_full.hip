// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

// ============================================================================
// Complete Direct RDNA2 (gfx1030) Wave32 Applio RVC Training Kernel Suite
// All kernels target VGPRs Spill = 0, ScratchSize = 0, 0-atomic deterministic.
//
// Family A — General Conv1d (stride=1, groups=1, same-length, arbitrary D, P):
//   1. rdna2_conv1d_fwd_dx_kernel<BM, IS_DX, HAS_BIAS>  (BM=64 or BM=32, BN=128, BK=32)
//   2. rdna2_conv1d_dw_64x64x64_partial + rdna2_conv1d_dw_smallc_partial
// Family B — Period Conv2d (K_W=1, stride=(S,1), groups=1, D_H=1):
//   3. rdna2_conv2d_kx1_fwd_64x128x32<HAS_BIAS> + rdna2_conv2d_kx1_fwd_co1<HAS_BIAS>
//   4. rdna2_conv2d_kx1_dx_64x128x32 (Phase-Split ih%S: ZERO wasted MACs, ZERO Col2Im!)
//   5. rdna2_conv2d_kx1_dw_64x64x32_partial (Split-N, shared coords, ZERO Im2Col!)
// Non-Conv:
//   6. rdna2_exact_adamw_multi (Single-launch FP64-accumulator AdamW + found_inf 0-bit skip)
// ============================================================================

typedef __fp16 half2_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float fdot2_f16(half2_t a, half2_t b, float c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_fdot2(a, b, c, false);
#else
    return c;
#endif
}

__device__ __forceinline__ half2_t make_h2(__half a, __half b) {
    __half2 p = __halves2half2(a, b);
    return *reinterpret_cast<const half2_t*>(&p);
}

__device__ __forceinline__ half2_t zero_h2() {
    return make_h2(__float2half(0.0f), __float2half(0.0f));
}

static inline void compute_fast_div(int d, uint32_t& mult, int& shift_m32) {
    if (d <= 1) { mult = 0; shift_m32 = 0; return; }
    int l = 0;
    while ((1u << l) < static_cast<uint32_t>(d)) ++l;
    uint64_t num = (1ULL << (31 + l)) + static_cast<uint64_t>(d - 1);
    mult = static_cast<uint32_t>(num / static_cast<uint64_t>(d));
    shift_m32 = l - 1;
}

__device__ __forceinline__ int fast_div_u32(int n, int d, uint32_t mult, int shift_m32) {
    if (d <= 1) return n;
    return static_cast<int>(__umulhi(static_cast<uint32_t>(n), mult) >> shift_m32);
}

static inline bool grid_ok(dim3 g) {
    return g.x > 0 && g.y > 0 && g.z > 0 && g.y <= 65535u && g.z <= 65535u;
}

__device__ __forceinline__ void mma_8x8_fdot2(
    float acc[8][8], const half2_t a[8], const half2_t b[8]
) {
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[i][j] = fdot2_f16(a[i], b[j], acc[i][j]);
}

__device__ __forceinline__ void load_8half_aligned_pair(
    const __half* row, int gt0, __half out[8]
) {
    // Load 8 contiguous halfs using two 16B-aligned int4 loads + pure register shift (0 scratch!).
    int off = gt0 & 7;
    const uint64_t* base = reinterpret_cast<const uint64_t*>(row + (gt0 - off));
    uint64_t r0, r1;
    if (off == 0) {
        int4 v = *reinterpret_cast<const int4*>(base);
        const uint64_t* q = reinterpret_cast<const uint64_t*>(&v);
        r0 = q[0]; r1 = q[1];
    } else {
        int4 v0 = *reinterpret_cast<const int4*>(base);
        int4 v1 = *reinterpret_cast<const int4*>(base + 2);
        const uint64_t* qa = reinterpret_cast<const uint64_t*>(&v0);
        const uint64_t* qb = reinterpret_cast<const uint64_t*>(&v1);
        bool ge4 = (off >= 4);
        uint64_t lo  = ge4 ? qa[1] : qa[0];
        uint64_t mid = ge4 ? qb[0] : qa[1];
        uint64_t hi  = ge4 ? qb[1] : qb[0];
        int sh = (off & 3) * 16;
        r0 = sh ? ((lo  >> sh) | (mid << (64 - sh))) : lo;
        r1 = sh ? ((mid >> sh) | (hi  << (64 - sh))) : mid;
    }
    *reinterpret_cast<uint64_t*>(&out[0]) = r0;
    *reinterpret_cast<uint64_t*>(&out[4]) = r1;
}

// ============================================================================
// 1. General Conv1d (stride=1, groups=1, same-length) FWD & dX
//    IS_DX=false: Y[b, oc, t]  = bias[oc] + sum_{r,ic} W[oc,ic,r] * X[b,ic,t + r*D - P]
//    IS_DX=true : dX[b, ic, t] = sum_{r,oc} W[oc,ic,r] * dY[b,oc,t - r*D + P]
//    Grid: (ceil(M_ch/BM), ceil(T/128), B), Block: 256 (BM=64) or 128 (BM=32)
//    Thread tile: 4 M rows x 8 T cols = 32 FP32 accs!
//    Coalesced T-loads (16 threads x 8 half = 128 contiguous halfs), ZERO div/mod!
// ============================================================================
template <int BM, bool IS_DX, bool HAS_BIAS>
__attribute__((amdgpu_waves_per_eu(6, 8)))
__launch_bounds__(BM == 64 ? 256 : 128)
__global__ void rdna2_conv1d_fwd_dx_kernel(
    const __half* __restrict__ INP,   // X [B, CI, T] (fwd) or dY [B, CO, T] (dx)
    const __half* __restrict__ W,     // [CO, CI, R]
    const __half* __restrict__ BIAS,  // [CO] (fwd only)
    __half* __restrict__ OUT,         // Y [B, CO, T] (fwd) or dX [B, CI, T] (dx)
    int B, int CI, int CO, int T, int R, int D, int P
) {
    constexpr int BN = 128, BK = 32, BK2 = 16;
    constexpr int NTHR = (BM == 64) ? 256 : 128;
    const int M_ch = IS_DX ? CI : CO;
    const int K_ch = IS_DX ? CO : CI;

    const int bm = blockIdx.x * BM;
    const int bt = blockIdx.y * BN;
    const int b  = blockIdx.z;

    const int tid = threadIdx.x;
    const int ty = tid >> 4; // 0..15 (BM=64) or 0..7 (BM=32) -> 4 M rows
    const int tx = tid & 15; // 0..15 -> 8 T cols (tx*4 and 64+tx*4)

    alignas(16) __shared__ half2_t As[2][BK2][BM + 4];
    alignas(16) __shared__ half2_t Bs[2][BK2][BN + 4];

    float acc[4][8];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    const int n_kblk = (K_ch + BK - 1) / BK;
    const int total_steps = R * n_kblk;
    if (total_steps <= 0) return;

    const size_t inp_b_base = static_cast<size_t>(b) * K_ch * T;
    const __half* inp_b = INP + inp_b_base;

    // Staging registers for double-buffering
    // As: BM * BK2 half2s -> 4 half2/thr (both BM=64/256thr and BM=32/128thr!)
    // Bs: BK2 * 128 half2s = 2048 half2s -> 8 half2/thr (NTHR=256) or 16 half2/thr (NTHR=128)
    constexpr int B_PER_THR = (BN * BK2) / NTHR; // 8 or 16 half2s
    half2_t pa[4];
    half2_t pb[B_PER_THR];

    const int a_m_loc = tid >> 2;          // 0..BM-1
    const int a_k2_base = (tid & 3) * 4;   // 0, 4, 8, 12
    const int g_m = bm + a_m_loc;

    auto load_gmem = [&](int step_idx) {
        int rr = step_idx / n_kblk;
        int kb = step_idx - rr * n_kblk;
        int k0 = kb * BK;

        // 1. Load As: W[oc, ic, rr]
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int kk = k0 + (a_k2_base + u) * 2;
            __half h0 = __float2half(0.0f), h1 = __float2half(0.0f);
            if (g_m < M_ch) {
                if constexpr (!IS_DX) {
                    // oc = g_m, ic = kk, kk+1
                    size_t wbase = (static_cast<size_t>(g_m) * CI + kk) * R + rr;
                    if (kk < K_ch)     h0 = W[wbase];
                    if (kk + 1 < K_ch) h1 = W[wbase + R];
                } else {
                    // ic = g_m, oc = kk, kk+1
                    if (kk < K_ch)     h0 = W[(static_cast<size_t>(kk) * CI + g_m) * R + rr];
                    if (kk + 1 < K_ch) h1 = W[(static_cast<size_t>(kk + 1) * CI + g_m) * R + rr];
                }
            }
            pa[u] = make_h2(h0, h1);
        }

        // 2. Load Bs: coalesced along T!
        int shift = IS_DX ? (P - rr * D) : (rr * D - P);
        if constexpr (NTHR == 256) {
            // 16 k2 rows x 16 t-segments of 8 cols
            int k2 = tid >> 4;
            int t_loc0 = (tid & 15) * 8;
            int kk0 = k0 + k2 * 2;
            int kk1 = kk0 + 1;
            int gt0 = bt + t_loc0 + shift;
            const __half* r0 = (kk0 < K_ch) ? (inp_b + static_cast<size_t>(kk0) * T) : nullptr;
            const __half* r1 = (kk1 < K_ch) ? (inp_b + static_cast<size_t>(kk1) * T) : nullptr;
            if (gt0 >= 0 && gt0 + 7 < T) {
                int aln = gt0 & ~7;
                if (aln + 15 < T && ((reinterpret_cast<uintptr_t>(inp_b) & 15) == 0) && ((T & 7) == 0)) {
                    __half h0[8], h1[8];
                    if (r0) load_8half_aligned_pair(r0, gt0, h0);
                    else {
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) h0[u] = __float2half(0.0f);
                    }
                    if (r1) load_8half_aligned_pair(r1, gt0, h1);
                    else {
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) h1[u] = __float2half(0.0f);
                    }
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) pb[u] = make_h2(h0[u], h1[u]);
                } else {
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        __half v0 = r0 ? r0[gt0 + u] : __float2half(0.0f);
                        __half v1 = r1 ? r1[gt0 + u] : __float2half(0.0f);
                        pb[u] = make_h2(v0, v1);
                    }
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    int gt = gt0 + u;
                    __half v0 = (r0 && gt >= 0 && gt < T) ? r0[gt] : __float2half(0.0f);
                    __half v1 = (r1 && gt >= 0 && gt < T) ? r1[gt] : __float2half(0.0f);
                    pb[u] = make_h2(v0, v1);
                }
            }
        } else {
            // NTHR == 128: 16 k2 rows x 8 t-segments of 16 cols
            int k2 = tid >> 3;
            int t_loc0 = (tid & 7) * 16;
            int kk0 = k0 + k2 * 2;
            int kk1 = kk0 + 1;
            int gt0 = bt + t_loc0 + shift;
            const __half* r0 = (kk0 < K_ch) ? (inp_b + static_cast<size_t>(kk0) * T) : nullptr;
            const __half* r1 = (kk1 < K_ch) ? (inp_b + static_cast<size_t>(kk1) * T) : nullptr;
            if (gt0 >= 0 && gt0 + 15 < T) {
                #pragma unroll
                for (int u = 0; u < 16; ++u) {
                    __half v0 = r0 ? r0[gt0 + u] : __float2half(0.0f);
                    __half v1 = r1 ? r1[gt0 + u] : __float2half(0.0f);
                    pb[u] = make_h2(v0, v1);
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 16; ++u) {
                    int gt = gt0 + u;
                    __half v0 = (r0 && gt >= 0 && gt < T) ? r0[gt] : __float2half(0.0f);
                    __half v1 = (r1 && gt >= 0 && gt < T) ? r1[gt] : __float2half(0.0f);
                    pb[u] = make_h2(v0, v1);
                }
            }
        }
    };

    auto store_lds = [&](int buf) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) As[buf][a_k2_base + u][a_m_loc] = pa[u];
        if constexpr (NTHR == 256) {
            int k2 = tid >> 4;
            int t_loc0 = (tid & 15) * 8;
            #pragma unroll
            for (int u = 0; u < 8; ++u) Bs[buf][k2][t_loc0 + u] = pb[u];
        } else {
            int k2 = tid >> 3;
            int t_loc0 = (tid & 7) * 16;
            #pragma unroll
            for (int u = 0; u < 16; ++u) Bs[buf][k2][t_loc0 + u] = pb[u];
        }
    };

    load_gmem(0);
    store_lds(0);
    __syncthreads();

    const int a_off = ty * 4;
    const int b_off0 = tx * 4, b_off1 = 64 + tx * 4;
    int buf = 0;

    for (int st = 0; st < total_steps; ++st) {
        int nbuf = buf ^ 1;
        if (st + 1 < total_steps) load_gmem(st + 1);
        __builtin_amdgcn_sched_barrier(0);

        #pragma nounroll
        for (int kk = 0; kk < BK2; ++kk) {
            int4 av  = *reinterpret_cast<const int4*>(&As[buf][kk][a_off]);
            int4 bv0 = *reinterpret_cast<const int4*>(&Bs[buf][kk][b_off0]);
            int4 bv1 = *reinterpret_cast<const int4*>(&Bs[buf][kk][b_off1]);
            const half2_t* a = reinterpret_cast<const half2_t*>(&av);
            const half2_t* b0 = reinterpret_cast<const half2_t*>(&bv0);
            const half2_t* b1 = reinterpret_cast<const half2_t*>(&bv1);
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[i][0]=fdot2_f16(a[i],b0[0],acc[i][0]); acc[i][1]=fdot2_f16(a[i],b0[1],acc[i][1]);
                acc[i][2]=fdot2_f16(a[i],b0[2],acc[i][2]); acc[i][3]=fdot2_f16(a[i],b0[3],acc[i][3]);
                acc[i][4]=fdot2_f16(a[i],b1[0],acc[i][4]); acc[i][5]=fdot2_f16(a[i],b1[1],acc[i][5]);
                acc[i][6]=fdot2_f16(a[i],b1[2],acc[i][6]); acc[i][7]=fdot2_f16(a[i],b1[3],acc[i][7]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }

        if (st + 1 < total_steps) {
            store_lds(nbuf);
            __syncthreads();
            buf = nbuf;
        }
    }

    float bv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int m = bm + a_off + i;
        bv[i] = (HAS_BIAS && !IS_DX && m < M_ch) ? __half2float(BIAS[m]) : 0.0f;
    }

    __half* out_b = OUT + static_cast<size_t>(b) * M_ch * T;
    int t0 = bt + b_off0;
    int t1 = bt + b_off1;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int m = bm + a_off + i;
        if (m >= M_ch) continue;
        __half* dst = out_b + static_cast<size_t>(m) * T;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (t0 + j < T) {
                float v = acc[i][j] + bv[i];
                dst[t0 + j] = __float2half(v);
            }
            if (t1 + j < T) {
                float v = acc[i][4 + j] + bv[i];
                dst[t1 + j] = __float2half(v);
            }
        }
    }
}

// ============================================================================
// 2. Conv1d dW (Coalesced-T Split-T, 64x64x64 fdot2 + Small-C scalar-shuffle)
// ============================================================================
__attribute__((amdgpu_waves_per_eu(6, 8)))
__launch_bounds__(256)
__global__ void rdna2_conv1d_dw_64x64x64_partial(
    const __half* __restrict__ X,
    const __half* __restrict__ dY,
    float* __restrict__ PART,
    int B, int CI, int CO, int T, int R, int D, int P, int split_t
) {
    constexpr int BM = 64, BN = 64, BK = 64, BK2 = 32;
    const int n_oc = (CO + BM - 1) / BM;
    const int pid = blockIdx.x;
    const int oc0 = (pid % n_oc) * BM;
    const int ic0 = (pid / n_oc) * BN;
    const int rr = blockIdx.y;
    const int bs = blockIdx.z;
    const int b  = bs / split_t;
    const int st = bs % split_t;

    const int chunks_total = (T + BK - 1) / BK;
    const int chunks_per = (chunks_total + split_t - 1) / split_t;
    const int c_start = st * chunks_per;
    const int c_end = min(c_start + chunks_per, chunks_total);

    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;

    alignas(16) __shared__ half2_t As[2][BK2][BM + 4];
    alignas(16) __shared__ half2_t Bs[2][BK2][BN + 4];

    float acc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};

    if (c_start < c_end) {
        const int ch_loc = tid >> 2;
        const int t_seg  = (tid & 3) * 16;
        const int t_seg2 = t_seg >> 1;
        const int g_oc = oc0 + ch_loc;
        const int g_ic = ic0 + ch_loc;
        const int x_shift = rr * D - P;

        const __half* dy_row = (g_oc < CO) ? (dY + (static_cast<size_t>(b) * CO + g_oc) * T) : nullptr;
        const __half* x_row  = (g_ic < CI) ? (X  + (static_cast<size_t>(b) * CI + g_ic) * T) : nullptr;

        half2_t pa[8], pb[8];

        auto load_gmem = [&](int c_idx) {
            int t0 = c_idx * BK + t_seg;
            if (dy_row != nullptr && t0 + 15 < T && ((reinterpret_cast<uintptr_t>(dy_row + t0) & 15) == 0)) {
                int4 v0 = *reinterpret_cast<const int4*>(dy_row + t0);
                int4 v1 = *reinterpret_cast<const int4*>(dy_row + t0 + 8);
                const half2_t* h0 = reinterpret_cast<const half2_t*>(&v0);
                const half2_t* h1 = reinterpret_cast<const half2_t*>(&v1);
                pa[0]=h0[0]; pa[1]=h0[1]; pa[2]=h0[2]; pa[3]=h0[3];
                pa[4]=h1[0]; pa[5]=h1[1]; pa[6]=h1[2]; pa[7]=h1[3];
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    int tt = t0 + u * 2;
                    __half h0 = (dy_row != nullptr && tt < T) ? dy_row[tt] : __float2half(0.0f);
                    __half h1 = (dy_row != nullptr && tt+1 < T) ? dy_row[tt+1] : __float2half(0.0f);
                    pa[u] = make_h2(h0, h1);
                }
            }

            int xt0 = t0 + x_shift;
            if (x_row != nullptr && xt0 >= 0 && xt0 + 15 < T) {
                int aln = xt0 & ~7;
                if (aln + 23 < T && ((reinterpret_cast<uintptr_t>(x_row) & 15) == 0)) {
                    int off = xt0 & 7;
                    int4 w0 = *reinterpret_cast<const int4*>(x_row + aln);
                    int4 w1 = *reinterpret_cast<const int4*>(x_row + aln + 8);
                    int4 w2 = *reinterpret_cast<const int4*>(x_row + aln + 16);
                    const uint64_t* qa = reinterpret_cast<const uint64_t*>(&w0);
                    const uint64_t* qb = reinterpret_cast<const uint64_t*>(&w1);
                    const uint64_t* qc = reinterpret_cast<const uint64_t*>(&w2);
                    bool ge4 = (off >= 4);
                    uint64_t s0 = ge4 ? qa[1] : qa[0];
                    uint64_t s1 = ge4 ? qb[0] : qa[1];
                    uint64_t s2 = ge4 ? qb[1] : qb[0];
                    uint64_t s3 = ge4 ? qc[0] : qb[1];
                    uint64_t s4 = ge4 ? qc[1] : qc[0];
                    int sh = (off & 3) * 16;
                    uint64_t r0 = sh ? ((s0 >> sh) | (s1 << (64 - sh))) : s0;
                    uint64_t r1 = sh ? ((s1 >> sh) | (s2 << (64 - sh))) : s1;
                    uint64_t r2 = sh ? ((s2 >> sh) | (s3 << (64 - sh))) : s2;
                    uint64_t r3 = sh ? ((s3 >> sh) | (s4 << (64 - sh))) : s3;
                    *reinterpret_cast<uint64_t*>(&pb[0]) = r0;
                    *reinterpret_cast<uint64_t*>(&pb[2]) = r1;
                    *reinterpret_cast<uint64_t*>(&pb[4]) = r2;
                    *reinterpret_cast<uint64_t*>(&pb[6]) = r3;
                } else {
                    const __half* xp = x_row + xt0;
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) pb[u] = make_h2(xp[u*2], xp[u*2+1]);
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    int xt = xt0 + u * 2;
                    __half h0 = (x_row != nullptr && xt >= 0 && xt < T) ? x_row[xt] : __float2half(0.0f);
                    __half h1 = (x_row != nullptr && xt+1 >= 0 && xt+1 < T) ? x_row[xt+1] : __float2half(0.0f);
                    pb[u] = make_h2(h0, h1);
                }
            }
        };

        auto store_lds = [&](int buf) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                As[buf][t_seg2 + u][ch_loc] = pa[u];
                Bs[buf][t_seg2 + u][ch_loc] = pb[u];
            }
        };

        load_gmem(c_start);
        store_lds(0);
        __syncthreads();

        const int a_off = ty * 4, b_off = tx * 4;
        int buf = 0;
        for (int ci = c_start; ci < c_end; ++ci) {
            int nbuf = buf ^ 1;
            if (ci + 1 < c_end) load_gmem(ci + 1);
            __builtin_amdgcn_sched_barrier(0);
            #pragma nounroll
            for (int kk = 0; kk < BK2; ++kk) {
                int4 av = *reinterpret_cast<const int4*>(&As[buf][kk][a_off]);
                int4 bv = *reinterpret_cast<const int4*>(&Bs[buf][kk][b_off]);
                const half2_t* a = reinterpret_cast<const half2_t*>(&av);
                const half2_t* b = reinterpret_cast<const half2_t*>(&bv);
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[i][0]=fdot2_f16(a[i],b[0],acc[i][0]); acc[i][1]=fdot2_f16(a[i],b[1],acc[i][1]);
                    acc[i][2]=fdot2_f16(a[i],b[2],acc[i][2]); acc[i][3]=fdot2_f16(a[i],b[3],acc[i][3]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            if (ci + 1 < c_end) {
                store_lds(nbuf);
                __syncthreads();
                buf = nbuf;
            }
        }
    }

    const size_t w_stride = static_cast<size_t>(CO) * CI * R;
    float* dst_bs = PART + static_cast<size_t>(bs) * w_stride;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int oc = oc0 + ty * 4 + i;
        if (oc >= CO) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int ic = ic0 + tx * 4 + j;
            if (ic >= CI) continue;
            dst_bs[(static_cast<size_t>(oc) * CI + ic) * R + rr] = acc[i][j];
        }
    }
}

__launch_bounds__(256)
__global__ void rdna2_conv1d_dw_smallc_partial(
    const __half* __restrict__ X,
    const __half* __restrict__ dY,
    float* __restrict__ PART,
    int B, int CI, int CO, int T, int R, int D, int P, int split_t
) {
    const int pair = blockIdx.x;
    const int oc = pair / CI;
    const int ic = pair % CI;
    const int rr = blockIdx.y;
    const int bs = blockIdx.z;
    const int b  = bs / split_t;
    const int st = bs % split_t;

    const int per = (T + split_t - 1) / split_t;
    const int t0 = st * per;
    const int t1 = min(t0 + per, T);
    const int x_shift = rr * D - P;

    const __half* dy_row = dY + (static_cast<size_t>(b) * CO + oc) * T;
    const __half* x_row  = X  + (static_cast<size_t>(b) * CI + ic) * T;

    float sum = 0.0f;
    const int tid = threadIdx.x;
    for (int t = t0 + tid; t < t1; t += 256) {
        int xt = t + x_shift;
        if (xt >= 0 && xt < T) sum += __half2float(dy_row[t]) * __half2float(x_row[xt]);
    }
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) sum += __shfl_xor(sum, sh, 32);
    __shared__ float wsum[8];
    if ((tid & 31) == 0) wsum[tid >> 5] = sum;
    __syncthreads();
    if (tid < 8) {
        float tot = wsum[tid];
        #pragma unroll
        for (int sh = 4; sh > 0; sh >>= 1) tot += __shfl_xor(tot, sh, 32);
        if (tid == 0) {
            size_t w_stride = static_cast<size_t>(CO) * CI * R;
            PART[static_cast<size_t>(bs) * w_stride + (static_cast<size_t>(oc) * CI + ic) * R + rr] = tot;
        }
    }
}

__launch_bounds__(256)
__global__ void rdna2_dw_reduce_fp16(
    const float* __restrict__ PART,
    __half* __restrict__ DW,
    int total_w, int total_splits
) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= total_w) return;
    float s = 0.0f;
    for (int sp = 0; sp < total_splits; ++sp) s += PART[static_cast<size_t>(sp) * total_w + idx];
    DW[idx] = __float2half(s);
}

// ============================================================================
// 2b. High-Throughput Conv1d dW: 128x128x32 (acc[8][8] + ds_read_b128) & 32x32x32 (0% waste)
//     + Strided Small-C dW (covers 1->32, 1->64 S=2, 1->128 S=4, 32->1 K=7)
// ============================================================================
template <bool DIRECT_FP16>
__attribute__((amdgpu_waves_per_eu(4, 8)))
__launch_bounds__(256)
__global__ void rdna2_conv1d_dw_128x128x32_partial(
    const __half* __restrict__ X,
    const __half* __restrict__ dY,
    float* __restrict__ PART,
    __half* __restrict__ DW,
    int B, int CI, int CO, int T, int R, int D, int P, int split_t
) {
    constexpr int BM = 128, BN = 128, BK = 32, BK2 = 16;
    const int n_oc = (CO + BM - 1) / BM;
    const int pid = blockIdx.x;
    const int oc0 = (pid % n_oc) * BM;
    const int ic0 = (pid / n_oc) * BN;
    const int rr = blockIdx.y;
    const int bs = blockIdx.z;
    const int b  = bs / split_t;
    const int st = bs % split_t;

    const int chunks_total = (T + BK - 1) / BK;
    const int chunks_per = (chunks_total + split_t - 1) / split_t;
    const int c_start = st * chunks_per;
    const int c_end = min(c_start + chunks_per, chunks_total);

    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;

    alignas(16) __shared__ half2_t As[2][BK2][BM + 4];
    alignas(16) __shared__ half2_t Bs[2][BK2][BN + 4];

    float acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    if (c_start < c_end) {
        // 32 consecutive channels per warp -> 0 LDS store bank conflicts!
        const int ch_loc = tid & 127;
        const int t_seg  = (tid >> 7) * 16;
        const int t_seg2 = t_seg >> 1;
        const int g_oc = oc0 + ch_loc;
        const int g_ic = ic0 + ch_loc;
        const int x_shift = rr * D - P;

        const __half* dy_row = (g_oc < CO) ? (dY + (static_cast<size_t>(b) * CO + g_oc) * T) : nullptr;
        const __half* x_row  = (g_ic < CI) ? (X  + (static_cast<size_t>(b) * CI + g_ic) * T) : nullptr;

        half2_t pa[8], pb[8];

        auto load_gmem = [&](int c_idx) {
            int t0 = c_idx * BK + t_seg;
            if (dy_row != nullptr && t0 + 15 < T && ((reinterpret_cast<uintptr_t>(dy_row + t0) & 15) == 0)) {
                int4 v0 = *reinterpret_cast<const int4*>(dy_row + t0);
                int4 v1 = *reinterpret_cast<const int4*>(dy_row + t0 + 8);
                const half2_t* h0 = reinterpret_cast<const half2_t*>(&v0);
                const half2_t* h1 = reinterpret_cast<const half2_t*>(&v1);
                pa[0]=h0[0]; pa[1]=h0[1]; pa[2]=h0[2]; pa[3]=h0[3];
                pa[4]=h1[0]; pa[5]=h1[1]; pa[6]=h1[2]; pa[7]=h1[3];
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    int tt = t0 + u * 2;
                    __half h0 = (dy_row != nullptr && tt < T) ? dy_row[tt] : __float2half(0.0f);
                    __half h1 = (dy_row != nullptr && tt + 1 < T) ? dy_row[tt + 1] : __float2half(0.0f);
                    pa[u] = make_h2(h0, h1);
                }
            }

            int xt0 = t0 + x_shift;
            if (x_row != nullptr && xt0 >= 0 && xt0 + 15 < T) {
                int aln = xt0 & ~7;
                if (aln + 23 < T && ((reinterpret_cast<uintptr_t>(x_row) & 15) == 0)) {
                    int off = xt0 & 7;
                    int4 w0 = *reinterpret_cast<const int4*>(x_row + aln);
                    int4 w1 = *reinterpret_cast<const int4*>(x_row + aln + 8);
                    int4 w2 = *reinterpret_cast<const int4*>(x_row + aln + 16);
                    const uint64_t* qa = reinterpret_cast<const uint64_t*>(&w0);
                    const uint64_t* qb = reinterpret_cast<const uint64_t*>(&w1);
                    const uint64_t* qc = reinterpret_cast<const uint64_t*>(&w2);
                    bool ge4 = (off >= 4);
                    uint64_t s0 = ge4 ? qa[1] : qa[0];
                    uint64_t s1 = ge4 ? qb[0] : qa[1];
                    uint64_t s2 = ge4 ? qb[1] : qb[0];
                    uint64_t s3 = ge4 ? qc[0] : qb[1];
                    uint64_t s4 = ge4 ? qc[1] : qc[0];
                    int sh = (off & 3) * 16;
                    uint64_t r0 = sh ? ((s0 >> sh) | (s1 << (64 - sh))) : s0;
                    uint64_t r1 = sh ? ((s1 >> sh) | (s2 << (64 - sh))) : s1;
                    uint64_t r2 = sh ? ((s2 >> sh) | (s3 << (64 - sh))) : s2;
                    uint64_t r3 = sh ? ((s3 >> sh) | (s4 << (64 - sh))) : s3;
                    *reinterpret_cast<uint64_t*>(&pb[0]) = r0;
                    *reinterpret_cast<uint64_t*>(&pb[2]) = r1;
                    *reinterpret_cast<uint64_t*>(&pb[4]) = r2;
                    *reinterpret_cast<uint64_t*>(&pb[6]) = r3;
                } else {
                    const __half* xp = x_row + xt0;
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) pb[u] = make_h2(xp[u * 2], xp[u * 2 + 1]);
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    int xt = xt0 + u * 2;
                    __half h0 = (x_row != nullptr && xt >= 0 && xt < T) ? x_row[xt] : __float2half(0.0f);
                    __half h1 = (x_row != nullptr && xt + 1 >= 0 && xt + 1 < T) ? x_row[xt + 1] : __float2half(0.0f);
                    pb[u] = make_h2(h0, h1);
                }
            }
        };

        auto store_lds = [&](int buf) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                As[buf][t_seg2 + u][ch_loc] = pa[u];
                Bs[buf][t_seg2 + u][ch_loc] = pb[u];
            }
        };

        load_gmem(c_start);
        store_lds(0);
        __syncthreads();

        const int a_off = ty * 4;
        const int b_off = tx * 4;
        int buf = 0;
        for (int ci = c_start; ci < c_end; ++ci) {
            int nbuf = buf ^ 1;
            if (ci + 1 < c_end) load_gmem(ci + 1);
            __builtin_amdgcn_sched_barrier(0);
            #pragma nounroll
            for (int kk = 0; kk < BK2; ++kk) {
                int4 bv0 = *reinterpret_cast<const int4*>(&Bs[buf][kk][b_off]);
                int4 bv1 = *reinterpret_cast<const int4*>(&Bs[buf][kk][b_off + 64]);
                int4 av0 = *reinterpret_cast<const int4*>(&As[buf][kk][a_off]);
                const half2_t* b0 = reinterpret_cast<const half2_t*>(&bv0);
                const half2_t* b1 = reinterpret_cast<const half2_t*>(&bv1);
                const half2_t* a0 = reinterpret_cast<const half2_t*>(&av0);
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[i][0]=fdot2_f16(a0[i],b0[0],acc[i][0]); acc[i][1]=fdot2_f16(a0[i],b0[1],acc[i][1]);
                    acc[i][2]=fdot2_f16(a0[i],b0[2],acc[i][2]); acc[i][3]=fdot2_f16(a0[i],b0[3],acc[i][3]);
                    acc[i][4]=fdot2_f16(a0[i],b1[0],acc[i][4]); acc[i][5]=fdot2_f16(a0[i],b1[1],acc[i][5]);
                    acc[i][6]=fdot2_f16(a0[i],b1[2],acc[i][6]); acc[i][7]=fdot2_f16(a0[i],b1[3],acc[i][7]);
                }
                int4 av1 = *reinterpret_cast<const int4*>(&As[buf][kk][a_off + 64]);
                const half2_t* a1 = reinterpret_cast<const half2_t*>(&av1);
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[i+4][0]=fdot2_f16(a1[i],b0[0],acc[i+4][0]); acc[i+4][1]=fdot2_f16(a1[i],b0[1],acc[i+4][1]);
                    acc[i+4][2]=fdot2_f16(a1[i],b0[2],acc[i+4][2]); acc[i+4][3]=fdot2_f16(a1[i],b0[3],acc[i+4][3]);
                    acc[i+4][4]=fdot2_f16(a1[i],b1[0],acc[i+4][4]); acc[i+4][5]=fdot2_f16(a1[i],b1[1],acc[i+4][5]);
                    acc[i+4][6]=fdot2_f16(a1[i],b1[2],acc[i+4][6]); acc[i+4][7]=fdot2_f16(a1[i],b1[3],acc[i+4][7]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            if (ci + 1 < c_end) {
                store_lds(nbuf);
                __syncthreads();
                buf = nbuf;
            }
        }
    }

    if constexpr (DIRECT_FP16) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int oc = oc0 + (i >= 4 ? 64 : 0) + ty * 4 + (i & 3);
            if (oc >= CO) continue;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int ic = ic0 + (j >= 4 ? 64 : 0) + tx * 4 + (j & 3);
                if (ic >= CI) continue;
                DW[(static_cast<size_t>(oc) * CI + ic) * R + rr] = __float2half(acc[i][j]);
            }
        }
    } else {
        const size_t w_stride = static_cast<size_t>(CO) * CI * R;
        float* dst_bs = PART + static_cast<size_t>(bs) * w_stride;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int oc = oc0 + (i >= 4 ? 64 : 0) + ty * 4 + (i & 3);
            if (oc >= CO) continue;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int ic = ic0 + (j >= 4 ? 64 : 0) + tx * 4 + (j & 3);
                if (ic >= CI) continue;
                dst_bs[(static_cast<size_t>(oc) * CI + ic) * R + rr] = acc[i][j];
            }
        }
    }
}

// 32x32x32 zero-waste Conv1d dW for CI<=32, CO<=32 (64 threads, 100% active MACs!)
__attribute__((amdgpu_waves_per_eu(4, 8)))
__launch_bounds__(64)
__global__ void rdna2_conv1d_dw_32x32x32_partial(
    const __half* __restrict__ X,
    const __half* __restrict__ dY,
    float* __restrict__ PART,
    int B, int CI, int CO, int T, int R, int D, int P, int split_t
) {
    constexpr int BM = 32, BN = 32, BK = 32, BK2 = 16;
    const int n_oc = (CO + BM - 1) / BM;
    const int pid = blockIdx.x;
    const int oc0 = (pid % n_oc) * BM;
    const int ic0 = (pid / n_oc) * BN;
    const int rr = blockIdx.y;
    const int bs = blockIdx.z;
    const int b  = bs / split_t;
    const int st = bs % split_t;

    const int chunks_total = (T + BK - 1) / BK;
    const int chunks_per = (chunks_total + split_t - 1) / split_t;
    const int c_start = st * chunks_per;
    const int c_end = min(c_start + chunks_per, chunks_total);

    const int tid = threadIdx.x; // 0..63
    const int ty = tid >> 3;     // 0..7
    const int tx = tid & 7;      // 0..7

    alignas(16) __shared__ half2_t As[2][BK2][BM + 4];
    alignas(16) __shared__ half2_t Bs[2][BK2][BN + 4];

    float acc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};

    if (c_start < c_end) {
        const int ch_loc = tid & 31;
        const int t_seg  = (tid >> 5) * 16;
        const int t_seg2 = t_seg >> 1;
        const int g_oc = oc0 + ch_loc;
        const int g_ic = ic0 + ch_loc;
        const int x_shift = rr * D - P;

        const __half* dy_row = (g_oc < CO) ? (dY + (static_cast<size_t>(b) * CO + g_oc) * T) : nullptr;
        const __half* x_row  = (g_ic < CI) ? (X  + (static_cast<size_t>(b) * CI + g_ic) * T) : nullptr;

        half2_t pa[8], pb[8];

        auto load_gmem = [&](int c_idx) {
            int t0 = c_idx * BK + t_seg;
            if (dy_row != nullptr && t0 + 15 < T && ((reinterpret_cast<uintptr_t>(dy_row + t0) & 15) == 0)) {
                int4 v0 = *reinterpret_cast<const int4*>(dy_row + t0);
                int4 v1 = *reinterpret_cast<const int4*>(dy_row + t0 + 8);
                const half2_t* h0 = reinterpret_cast<const half2_t*>(&v0);
                const half2_t* h1 = reinterpret_cast<const half2_t*>(&v1);
                pa[0]=h0[0]; pa[1]=h0[1]; pa[2]=h0[2]; pa[3]=h0[3];
                pa[4]=h1[0]; pa[5]=h1[1]; pa[6]=h1[2]; pa[7]=h1[3];
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    int tt = t0 + u * 2;
                    __half h0 = (dy_row != nullptr && tt < T) ? dy_row[tt] : __float2half(0.0f);
                    __half h1 = (dy_row != nullptr && tt + 1 < T) ? dy_row[tt + 1] : __float2half(0.0f);
                    pa[u] = make_h2(h0, h1);
                }
            }

            int xt0 = t0 + x_shift;
            if (x_row != nullptr && xt0 >= 0 && xt0 + 15 < T) {
                int aln = xt0 & ~7;
                if (aln + 23 < T && ((reinterpret_cast<uintptr_t>(x_row) & 15) == 0)) {
                    int off = xt0 & 7;
                    int4 w0 = *reinterpret_cast<const int4*>(x_row + aln);
                    int4 w1 = *reinterpret_cast<const int4*>(x_row + aln + 8);
                    int4 w2 = *reinterpret_cast<const int4*>(x_row + aln + 16);
                    const uint64_t* qa = reinterpret_cast<const uint64_t*>(&w0);
                    const uint64_t* qb = reinterpret_cast<const uint64_t*>(&w1);
                    const uint64_t* qc = reinterpret_cast<const uint64_t*>(&w2);
                    bool ge4 = (off >= 4);
                    uint64_t s0 = ge4 ? qa[1] : qa[0];
                    uint64_t s1 = ge4 ? qb[0] : qa[1];
                    uint64_t s2 = ge4 ? qb[1] : qb[0];
                    uint64_t s3 = ge4 ? qc[0] : qb[1];
                    uint64_t s4 = ge4 ? qc[1] : qc[0];
                    int sh = (off & 3) * 16;
                    uint64_t r0 = sh ? ((s0 >> sh) | (s1 << (64 - sh))) : s0;
                    uint64_t r1 = sh ? ((s1 >> sh) | (s2 << (64 - sh))) : s1;
                    uint64_t r2 = sh ? ((s2 >> sh) | (s3 << (64 - sh))) : s2;
                    uint64_t r3 = sh ? ((s3 >> sh) | (s4 << (64 - sh))) : s3;
                    *reinterpret_cast<uint64_t*>(&pb[0]) = r0;
                    *reinterpret_cast<uint64_t*>(&pb[2]) = r1;
                    *reinterpret_cast<uint64_t*>(&pb[4]) = r2;
                    *reinterpret_cast<uint64_t*>(&pb[6]) = r3;
                } else {
                    const __half* xp = x_row + xt0;
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) pb[u] = make_h2(xp[u * 2], xp[u * 2 + 1]);
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    int xt = xt0 + u * 2;
                    __half h0 = (x_row != nullptr && xt >= 0 && xt < T) ? x_row[xt] : __float2half(0.0f);
                    __half h1 = (x_row != nullptr && xt + 1 >= 0 && xt + 1 < T) ? x_row[xt + 1] : __float2half(0.0f);
                    pb[u] = make_h2(h0, h1);
                }
            }
        };

        auto store_lds = [&](int buf) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                As[buf][t_seg2 + u][ch_loc] = pa[u];
                Bs[buf][t_seg2 + u][ch_loc] = pb[u];
            }
        };

        load_gmem(c_start);
        store_lds(0);
        __syncthreads();

        const int a_off = ty * 4, b_off = tx * 4;
        int buf = 0;
        for (int ci = c_start; ci < c_end; ++ci) {
            int nbuf = buf ^ 1;
            if (ci + 1 < c_end) load_gmem(ci + 1);
            __builtin_amdgcn_sched_barrier(0);
            #pragma nounroll
            for (int kk = 0; kk < BK2; ++kk) {
                int4 av = *reinterpret_cast<const int4*>(&As[buf][kk][a_off]);
                int4 bv = *reinterpret_cast<const int4*>(&Bs[buf][kk][b_off]);
                const half2_t* a = reinterpret_cast<const half2_t*>(&av);
                const half2_t* b = reinterpret_cast<const half2_t*>(&bv);
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[i][0]=fdot2_f16(a[i],b[0],acc[i][0]); acc[i][1]=fdot2_f16(a[i],b[1],acc[i][1]);
                    acc[i][2]=fdot2_f16(a[i],b[2],acc[i][2]); acc[i][3]=fdot2_f16(a[i],b[3],acc[i][3]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            if (ci + 1 < c_end) {
                store_lds(nbuf);
                __syncthreads();
                buf = nbuf;
            }
        }
    }

    const size_t w_stride = static_cast<size_t>(CO) * CI * R;
    float* dst_bs = PART + static_cast<size_t>(bs) * w_stride;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int oc = oc0 + ty * 4 + i;
        if (oc >= CO) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int ic = ic0 + tx * 4 + j;
            if (ic >= CI) continue;
            dst_bs[(static_cast<size_t>(oc) * CI + ic) * R + rr] = acc[i][j];
        }
    }
}

// General strided small-C Conv1d dW (handles 1->32 K1, 1->64 K4 S2, 1->128 K8 S4, 32->1 K7!)
__launch_bounds__(256)
__global__ void rdna2_conv1d_dw_smallc_stride_partial(
    const __half* __restrict__ X,
    const __half* __restrict__ dY,
    float* __restrict__ PART,
    int B, int CI, int CO, int TI, int TO, int R, int S, int D, int P, int split_t
) {
    const int pair = blockIdx.x;
    const int oc = pair / CI;
    const int ic = pair % CI;
    const int rr = blockIdx.y;
    const int bs = blockIdx.z;
    const int b  = bs / split_t;
    const int st = bs % split_t;

    const int per = (TO + split_t - 1) / split_t;
    const int t0 = st * per;
    const int t1 = min(t0 + per, TO);
    const int x_shift = rr * D - P;

    const __half* dy_row = dY + (static_cast<size_t>(b) * CO + oc) * TO;
    const __half* x_row  = X  + (static_cast<size_t>(b) * CI + ic) * TI;

    float sum = 0.0f;
    const int tid = threadIdx.x;
    if (S == 1) {
        int t = t0 + tid * 2;
        for (; t + 1 < t1; t += 512) {
            int xt = t + x_shift;
            if (xt >= 0 && xt + 1 < TI) {
                half2_t dv = make_h2(dy_row[t], dy_row[t + 1]);
                half2_t xv = make_h2(x_row[xt], x_row[xt + 1]);
                sum = fdot2_f16(dv, xv, sum);
            } else {
                if (xt >= 0 && xt < TI) sum += __half2float(dy_row[t]) * __half2float(x_row[xt]);
                if (xt + 1 >= 0 && xt + 1 < TI) sum += __half2float(dy_row[t + 1]) * __half2float(x_row[xt + 1]);
            }
        }
        if (t < t1) {
            int xt = t + x_shift;
            if (xt >= 0 && xt < TI) sum += __half2float(dy_row[t]) * __half2float(x_row[xt]);
        }
    } else {
        for (int t = t0 + tid; t < t1; t += 256) {
            int xt = t * S + x_shift;
            if (xt >= 0 && xt < TI) sum += __half2float(dy_row[t]) * __half2float(x_row[xt]);
        }
    }
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) sum += __shfl_xor(sum, sh, 32);
    __shared__ float wsum[8];
    if ((tid & 31) == 0) wsum[tid >> 5] = sum;
    __syncthreads();
    if (tid < 8) {
        float tot = wsum[tid];
        #pragma unroll
        for (int sh = 4; sh > 0; sh >>= 1) tot += __shfl_xor(tot, sh, 32);
        if (tid == 0) {
            size_t w_stride = static_cast<size_t>(CO) * CI * R;
            PART[static_cast<size_t>(bs) * w_stride + (static_cast<size_t>(oc) * CI + ic) * R + rr] = tot;
        }
    }
}

// ============================================================================
// 3. Period Conv2d (K_W=1, S_W=1, P_W=0, D_W=1) FWD (64x128x32 + CO=1 fast path)
// ============================================================================
template <bool HAS_BIAS>
__attribute__((amdgpu_waves_per_eu(6, 8)))
__launch_bounds__(256)
__global__ void rdna2_conv2d_kx1_fwd_64x128x32(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    const __half* __restrict__ BIAS,
    __half* __restrict__ Y,
    int B, int CI, int CO, int H, int Q, int R, int S, int D, int P, int HO
) {
    constexpr int BM = 64, BN = 128, BK = 32, BK2 = 16;
    const int N_tot = B * HO * Q;
    const int K_tot = CI * R;
    const int HOQ = HO * Q;
    const int HQ = H * Q;

    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;
    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;

    alignas(16) __shared__ half2_t As[2][BK2][BM + 4];
    alignas(16) __shared__ half2_t Bs[2][BK2][BN + 4];

    const int b_col_loc = tid & 127;
    const int b_k_base  = (tid >> 7) * 16;
    const int g_pos = bn + b_col_loc;
    const bool pos_valid = (g_pos < N_tot);
    const int g_b  = pos_valid ? (g_pos / HOQ) : 0;
    const int rem  = pos_valid ? (g_pos % HOQ) : 0;
    const int g_oh = rem / Q;
    const int g_q  = rem % Q;
    const size_t x_bq_base = (static_cast<size_t>(g_b) * CI) * HQ + g_q;

    const int a_row_loc = tid >> 2;
    const int a_k2_base = (tid & 3) * 4;
    const int g_oc = bm + a_row_loc;
    const __half* w_row = (g_oc < CO) ? (W + static_cast<size_t>(g_oc) * K_tot) : nullptr;

    float acc[4][8];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    half2_t pa[4];
    half2_t pb[8];

    auto load_gmem = [&](int k0) {
        int ak = k0 + a_k2_base * 2;
        if (w_row != nullptr && ak + 7 < K_tot && ((reinterpret_cast<uintptr_t>(w_row + ak) & 15) == 0)) {
            int4 v = *reinterpret_cast<const int4*>(w_row + ak);
            const half2_t* h2 = reinterpret_cast<const half2_t*>(&v);
            pa[0]=h2[0]; pa[1]=h2[1]; pa[2]=h2[2]; pa[3]=h2[3];
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int kk = ak + u * 2;
                __half h0 = (w_row != nullptr && kk < K_tot) ? w_row[kk] : __float2half(0.0f);
                __half h1 = (w_row != nullptr && kk + 1 < K_tot) ? w_row[kk + 1] : __float2half(0.0f);
                pa[u] = make_h2(h0, h1);
            }
        }

        if (pos_valid) {
            int k_cur = k0 + b_k_base;
            int ic = k_cur / R;
            int rr = k_cur % R;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                __half v0 = __float2half(0.0f), v1 = __float2half(0.0f);
                if (k_cur < K_tot) {
                    int ih = g_oh * S + rr * D - P;
                    if (ih >= 0 && ih < H) v0 = X[x_bq_base + (static_cast<size_t>(ic) * H + ih) * Q];
                }
                ++k_cur; ++rr; if (rr == R) { rr = 0; ++ic; }
                if (k_cur < K_tot) {
                    int ih = g_oh * S + rr * D - P;
                    if (ih >= 0 && ih < H) v1 = X[x_bq_base + (static_cast<size_t>(ic) * H + ih) * Q];
                }
                ++k_cur; ++rr; if (rr == R) { rr = 0; ++ic; }
                pb[u] = make_h2(v0, v1);
            }
        } else {
            half2_t z = zero_h2();
            #pragma unroll
            for (int u = 0; u < 8; ++u) pb[u] = z;
        }
    };

    auto store_lds = [&](int buf) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) As[buf][a_k2_base + u][a_row_loc] = pa[u];
        int bk2 = b_k_base >> 1;
        #pragma unroll
        for (int u = 0; u < 8; ++u) Bs[buf][bk2 + u][b_col_loc] = pb[u];
    };

    const int n_steps = (K_tot + BK - 1) / BK;
    load_gmem(0);
    store_lds(0);
    __syncthreads();

    const int a_off = ty * 4;
    const int b_off0 = tx * 4, b_off1 = 64 + tx * 4;
    int buf = 0;

    for (int step = 0; step < n_steps; ++step) {
        int next_buf = buf ^ 1;
        if (step + 1 < n_steps) load_gmem((step + 1) * BK);
        __builtin_amdgcn_sched_barrier(0);

        #pragma nounroll
        for (int kk = 0; kk < BK2; ++kk) {
            int4 av  = *reinterpret_cast<const int4*>(&As[buf][kk][a_off]);
            int4 bv0 = *reinterpret_cast<const int4*>(&Bs[buf][kk][b_off0]);
            int4 bv1 = *reinterpret_cast<const int4*>(&Bs[buf][kk][b_off1]);
            const half2_t* a = reinterpret_cast<const half2_t*>(&av);
            const half2_t* b0 = reinterpret_cast<const half2_t*>(&bv0);
            const half2_t* b1 = reinterpret_cast<const half2_t*>(&bv1);
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[i][0]=fdot2_f16(a[i],b0[0],acc[i][0]); acc[i][1]=fdot2_f16(a[i],b0[1],acc[i][1]);
                acc[i][2]=fdot2_f16(a[i],b0[2],acc[i][2]); acc[i][3]=fdot2_f16(a[i],b0[3],acc[i][3]);
                acc[i][4]=fdot2_f16(a[i],b1[0],acc[i][4]); acc[i][5]=fdot2_f16(a[i],b1[1],acc[i][5]);
                acc[i][6]=fdot2_f16(a[i],b1[2],acc[i][6]); acc[i][7]=fdot2_f16(a[i],b1[3],acc[i][7]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }

        if (step + 1 < n_steps) {
            store_lds(next_buf);
            __syncthreads();
            buf = next_buf;
        }
    }

    float bv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int oc = bm + a_off + i;
        bv[i] = (HAS_BIAS && oc < CO) ? __half2float(BIAS[oc]) : 0.0f;
    }

    const int cols[8] = {
        bn+b_off0+0, bn+b_off0+1, bn+b_off0+2, bn+b_off0+3,
        bn+b_off1+0, bn+b_off1+1, bn+b_off1+2, bn+b_off1+3
    };
    int cb[8], crem[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (cols[j] < N_tot) { cb[j] = cols[j] / HOQ; crem[j] = cols[j] % HOQ; }
        else { cb[j] = -1; crem[j] = 0; }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int oc = bm + a_off + i;
        if (oc >= CO) continue;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (cb[j] < 0) continue;
            float val = acc[i][j];
            if constexpr (HAS_BIAS) val += bv[i];
            Y[(static_cast<size_t>(cb[j]) * CO + oc) * HOQ + crem[j]] = __float2half(val);
        }
    }
}

// Fast specialized kernel for CO == 1 (MPD final conv: C1024 -> 1, K3x1)
template <bool HAS_BIAS>
__launch_bounds__(256)
__global__ void rdna2_conv2d_kx1_fwd_co1(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    const __half* __restrict__ BIAS,
    __half* __restrict__ Y,
    int B, int CI, int H, int Q, int R, int S, int D, int P, int HO
) {
    // 1 warp (32 lanes) computes 1 output position (b, oh, q) by reducing CI*R!
    const int warp_id = (blockIdx.x * 8) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int HOQ = HO * Q;
    const int N_tot = B * HOQ;
    if (warp_id >= N_tot) return;

    const int b = warp_id / HOQ;
    const int rem = warp_id % HOQ;
    const int oh = rem / Q;
    const int q  = rem % Q;
    const int HQ = H * Q;
    const size_t x_bq = static_cast<size_t>(b) * CI * HQ + q;

    float sum = 0.0f;
    for (int ic = lane; ic < CI; ic += 32) {
        size_t xc = x_bq + static_cast<size_t>(ic) * HQ;
        size_t wc = static_cast<size_t>(ic) * R;
        #pragma unroll
        for (int rr = 0; rr < R; ++rr) {
            int ih = oh * S + rr * D - P;
            if (ih >= 0 && ih < H) {
                sum += __half2float(X[xc + static_cast<size_t>(ih) * Q]) * __half2float(W[wc + rr]);
            }
        }
    }
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) sum += __shfl_xor(sum, sh, 32);
    if (lane == 0) {
        if constexpr (HAS_BIAS) sum += __half2float(BIAS[0]);
        Y[warp_id] = __float2half(sum);
    }
}

// ============================================================================
// 4. Period Conv2d (K_W=1, D_H=1, G=1) dX — Phase-Split Zero-Waste Implicit GEMM!
//    dX[b, ic, ih, q] = sum_{r: (ih+P-r)%S==0} sum_{oc} W[oc, ic, r] * dY[b, oc, (ih+P-r)/S, q]
//    Grid: (ceil(CI/64), max_pos_blocks_per_phase, S)
//    All 128 columns in a block share the exact same phase = ih % S -> ZERO wasted r steps!
// ============================================================================
__attribute__((amdgpu_waves_per_eu(6, 8)))
__launch_bounds__(256)
__global__ void rdna2_conv2d_kx1_dx_64x128x32(
    const __half* __restrict__ dY,
    const __half* __restrict__ W,
    __half* __restrict__ dX,
    int B, int CI, int CO, int H, int Q, int R, int S, int P, int HO
) {
    constexpr int BM = 64, BN = 128, BK = 32, BK2 = 16;
    const int phase = blockIdx.z; // 0 .. S-1
    if (phase >= H) return;
    const int H_p = (H - 1 - phase) / S + 1;
    const int N_phase = B * H_p * Q;
    const int bn = blockIdx.y * BN;
    if (bn >= N_phase) return;
    const int bm = blockIdx.x * BM;

    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;

    // Valid r values for this phase: (phase + P - r) % S == 0
    int r_start = ((phase + P) % S + S) % S;
    int n_valid_r = (r_start < R) ? ((R - 1 - r_start) / S + 1) : 0;

    const int HPQ = H_p * Q;
    const int HOQ = HO * Q;
    const int HQ = H * Q;

    float acc[4][8];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    const int n_oc_blk = (CO + BK - 1) / BK;
    const int total_steps = n_valid_r * n_oc_blk;

    if (total_steps > 0) {
        __shared__ half2_t As[2][BK2][BM + 4];
        __shared__ half2_t Bs[2][BK2][BN + 4];

        const int b_col_loc = tid & 127;
        const int b_k_base  = (tid >> 7) * 16; // 0 or 16 in oc
        const int g_pos = bn + b_col_loc;
        const bool pos_valid = (g_pos < N_phase);
        const int g_b  = pos_valid ? (g_pos / HPQ) : 0;
        const int rem  = pos_valid ? (g_pos % HPQ) : 0;
        const int g_ip = rem / Q;
        const int g_q  = rem % Q;
        const int g_ih = g_ip * S + phase;
        const size_t dy_bq_base = static_cast<size_t>(g_b) * CO * HOQ + g_q;

        const int a_row_loc = tid >> 2;        // 0..63 (ic)
        const int a_k2_base = (tid & 3) * 4;   // 0,4,8,12 in oc/2
        const int g_ic = bm + a_row_loc;

        half2_t pa[4];
        half2_t pb[8];

        auto load_gmem = [&](int st_idx) {
            int r_idx = st_idx / n_oc_blk;
            int ob    = st_idx - r_idx * n_oc_blk;
            int rr    = r_start + r_idx * S;
            int oc0   = ob * BK;

            // As: W[oc, ic, rr]
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int oc = oc0 + (a_k2_base + u) * 2;
                __half h0 = (g_ic < CI && oc < CO)     ? W[(static_cast<size_t>(oc) * CI + g_ic) * R + rr] : __float2half(0.0f);
                __half h1 = (g_ic < CI && oc + 1 < CO) ? W[(static_cast<size_t>(oc + 1) * CI + g_ic) * R + rr] : __float2half(0.0f);
                pa[u] = make_h2(h0, h1);
            }

            // Bs: dY[b, oc, oh, q] where oh = (g_ih + P - rr) / S
            int oh = (g_ih + P - rr) / S;
            if (pos_valid && (g_ih + P - rr) >= 0 && oh >= 0 && oh < HO) {
                size_t dy_base = dy_bq_base + static_cast<size_t>(oh) * Q;
                int oc_cur = oc0 + b_k_base;
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    int oc = oc_cur + u * 2;
                    __half v0 = (oc < CO)     ? dY[dy_base + static_cast<size_t>(oc) * HOQ] : __float2half(0.0f);
                    __half v1 = (oc + 1 < CO) ? dY[dy_base + static_cast<size_t>(oc + 1) * HOQ] : __float2half(0.0f);
                    pb[u] = make_h2(v0, v1);
                }
            } else {
                half2_t z = zero_h2();
                #pragma unroll
                for (int u = 0; u < 8; ++u) pb[u] = z;
            }
        };

        auto store_lds = [&](int buf) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) As[buf][a_k2_base + u][a_row_loc] = pa[u];
            int bk2 = b_k_base >> 1;
            #pragma unroll
            for (int u = 0; u < 8; ++u) Bs[buf][bk2 + u][b_col_loc] = pb[u];
        };

        load_gmem(0);
        store_lds(0);
        __syncthreads();

        const int a_off = ty * 4;
        const int b_off0 = tx * 4, b_off1 = 64 + tx * 4;
        int buf = 0;

        for (int st = 0; st < total_steps; ++st) {
            int nbuf = buf ^ 1;
            if (st + 1 < total_steps) load_gmem(st + 1);
            __builtin_amdgcn_sched_barrier(0);

            #pragma nounroll
            for (int kk = 0; kk < BK2; ++kk) {
                half2_t a0=As[buf][kk][a_off+0], a1=As[buf][kk][a_off+1];
                half2_t a2=As[buf][kk][a_off+2], a3=As[buf][kk][a_off+3];
                half2_t b0=Bs[buf][kk][b_off0+0], b1=Bs[buf][kk][b_off0+1], b2=Bs[buf][kk][b_off0+2], b3=Bs[buf][kk][b_off0+3];
                half2_t b4=Bs[buf][kk][b_off1+0], b5=Bs[buf][kk][b_off1+1], b6=Bs[buf][kk][b_off1+2], b7=Bs[buf][kk][b_off1+3];
                __builtin_amdgcn_sched_barrier(0);
                acc[0][0]=fdot2_f16(a0,b0,acc[0][0]); acc[0][1]=fdot2_f16(a0,b1,acc[0][1]); acc[0][2]=fdot2_f16(a0,b2,acc[0][2]); acc[0][3]=fdot2_f16(a0,b3,acc[0][3]);
                acc[0][4]=fdot2_f16(a0,b4,acc[0][4]); acc[0][5]=fdot2_f16(a0,b5,acc[0][5]); acc[0][6]=fdot2_f16(a0,b6,acc[0][6]); acc[0][7]=fdot2_f16(a0,b7,acc[0][7]);
                acc[1][0]=fdot2_f16(a1,b0,acc[1][0]); acc[1][1]=fdot2_f16(a1,b1,acc[1][1]); acc[1][2]=fdot2_f16(a1,b2,acc[1][2]); acc[1][3]=fdot2_f16(a1,b3,acc[1][3]);
                acc[1][4]=fdot2_f16(a1,b4,acc[1][4]); acc[1][5]=fdot2_f16(a1,b5,acc[1][5]); acc[1][6]=fdot2_f16(a1,b6,acc[1][6]); acc[1][7]=fdot2_f16(a1,b7,acc[1][7]);
                acc[2][0]=fdot2_f16(a2,b0,acc[2][0]); acc[2][1]=fdot2_f16(a2,b1,acc[2][1]); acc[2][2]=fdot2_f16(a2,b2,acc[2][2]); acc[2][3]=fdot2_f16(a2,b3,acc[2][3]);
                acc[2][4]=fdot2_f16(a2,b4,acc[2][4]); acc[2][5]=fdot2_f16(a2,b5,acc[2][5]); acc[2][6]=fdot2_f16(a2,b6,acc[2][6]); acc[2][7]=fdot2_f16(a2,b7,acc[2][7]);
                acc[3][0]=fdot2_f16(a3,b0,acc[3][0]); acc[3][1]=fdot2_f16(a3,b1,acc[3][1]); acc[3][2]=fdot2_f16(a3,b2,acc[3][2]); acc[3][3]=fdot2_f16(a3,b3,acc[3][3]);
                acc[3][4]=fdot2_f16(a3,b4,acc[3][4]); acc[3][5]=fdot2_f16(a3,b5,acc[3][5]); acc[3][6]=fdot2_f16(a3,b6,acc[3][6]); acc[3][7]=fdot2_f16(a3,b7,acc[3][7]);
                __builtin_amdgcn_sched_barrier(0);
            }

            if (st + 1 < total_steps) {
                store_lds(nbuf);
                __syncthreads();
                buf = nbuf;
            }
        }
    }

    const int a_off = ty * 4;
    const int b_off0 = tx * 4, b_off1 = 64 + tx * 4;
    const int cols[8] = {
        bn+b_off0+0, bn+b_off0+1, bn+b_off0+2, bn+b_off0+3,
        bn+b_off1+0, bn+b_off1+1, bn+b_off1+2, bn+b_off1+3
    };
    int cb[8], cihq[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (cols[j] < N_phase) {
            int g_b = cols[j] / HPQ;
            int rem = cols[j] % HPQ;
            int ih = (rem / Q) * S + phase;
            int q  = rem % Q;
            cb[j] = g_b;
            cihq[j] = ih * Q + q;
        } else {
            cb[j] = -1; cihq[j] = 0;
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int ic = bm + a_off + i;
        if (ic >= CI) continue;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (cb[j] < 0) continue;
            dX[(static_cast<size_t>(cb[j]) * CI + ic) * HQ + cihq[j]] = __float2half(acc[i][j]);
        }
    }
}

// ============================================================================
// 5. Period Conv2d (K_W=1, D_H=1, G=1) dW — 1-Barrier Half-Warp Coalesced 64x64x16
// ============================================================================
__attribute__((amdgpu_waves_per_eu(6, 8)))
__launch_bounds__(256)
__global__ void rdna2_conv2d_kx1_dw_64x64x32_partial(
    const __half* __restrict__ X,
    const __half* __restrict__ dY,
    float* __restrict__ PART, // [split_n, CO, CI, R]
    int B, int CI, int CO, int H, int Q, int R, int S, int P, int HO, int split_n
) {
    constexpr int BM = 64, BN = 64, BK = 32, BK2 = 16;
    const int n_oc = (CO + BM - 1) / BM;
    const int pid = blockIdx.x;
    const int oc0 = (pid % n_oc) * BM;
    const int ic0 = (pid / n_oc) * BN;
    const int rr  = blockIdx.y;
    const int sn  = blockIdx.z;

    const int HOQ = HO * Q;
    const int HQ  = H * Q;
    const int N_tot = B * HOQ;
    const int chunks_total = (N_tot + BK - 1) / BK;
    const int chunks_per = (chunks_total + split_n - 1) / split_n;
    const int c_start = sn * chunks_per;
    const int c_end = min(c_start + chunks_per, chunks_total);

    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;

    alignas(16) __shared__ half2_t As[2][BK2][BM + 4];
    alignas(16) __shared__ half2_t Bs[2][BK2][BN + 4];

    float acc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};

    if (c_start < c_end) {
        // 8 warps x 32 lanes: lane = k_loc (0..31 consecutive n!), warp = ch_grp (0..7 -> 8 channels each)
        const int k_loc = tid & 31;
        const int ch_base = (tid >> 5) * 8;
        const int k2_dst = k_loc >> 1;
        const bool is_even = ((k_loc & 1) == 0);

        uint16_t ha[8], hb[8];

        auto load_gmem = [&](int c_idx) {
            int n = c_idx * BK + k_loc;
            if (n < N_tot) {
                int b   = n / HOQ;
                int rem = n % HOQ;
                int oh  = rem / Q;
                int q   = rem % Q;
                int ih  = oh * S + rr - P;
                const __half* dp = dY + (static_cast<size_t>(b) * CO + oc0 + ch_base) * HOQ + rem;
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    int g_oc = oc0 + ch_base + u;
                    ha[u] = (g_oc < CO) ? __half_as_ushort(dp[static_cast<size_t>(u) * HOQ]) : 0;
                }
                if (ih >= 0 && ih < H) {
                    const __half* xp = X + (static_cast<size_t>(b) * CI + ic0 + ch_base) * HQ + (ih * Q + q);
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        int g_ic = ic0 + ch_base + u;
                        hb[u] = (g_ic < CI) ? __half_as_ushort(xp[static_cast<size_t>(u) * HQ]) : 0;
                    }
                } else {
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) hb[u] = 0;
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) { ha[u] = 0; hb[u] = 0; }
            }
        };

        auto store_lds = [&](int buf) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                uint32_t a_me = ha[u], a_ot = __shfl_xor(a_me, 1, 32);
                uint32_t b_me = hb[u], b_ot = __shfl_xor(b_me, 1, 32);
                if (is_even) {
                    uint32_t pa_u = (a_me & 0xFFFFu) | (a_ot << 16);
                    uint32_t pb_u = (b_me & 0xFFFFu) | (b_ot << 16);
                    As[buf][k2_dst][ch_base + u] = *reinterpret_cast<const half2_t*>(&pa_u);
                    Bs[buf][k2_dst][ch_base + u] = *reinterpret_cast<const half2_t*>(&pb_u);
                }
            }
        };

        load_gmem(c_start);
        store_lds(0);
        __syncthreads();

        const int a_off = ty * 4, b_off = tx * 4;
        int buf = 0;
        for (int ci = c_start; ci < c_end; ++ci) {
            int nbuf = buf ^ 1;
            if (ci + 1 < c_end) load_gmem(ci + 1);
            __builtin_amdgcn_sched_barrier(0);
            #pragma nounroll
            for (int kk = 0; kk < BK2; ++kk) {
                int4 av = *reinterpret_cast<const int4*>(&As[buf][kk][a_off]);
                int4 bv = *reinterpret_cast<const int4*>(&Bs[buf][kk][b_off]);
                const half2_t* a = reinterpret_cast<const half2_t*>(&av);
                const half2_t* b = reinterpret_cast<const half2_t*>(&bv);
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[i][0]=fdot2_f16(a[i],b[0],acc[i][0]); acc[i][1]=fdot2_f16(a[i],b[1],acc[i][1]);
                    acc[i][2]=fdot2_f16(a[i],b[2],acc[i][2]); acc[i][3]=fdot2_f16(a[i],b[3],acc[i][3]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            if (ci + 1 < c_end) {
                store_lds(nbuf);
                __syncthreads();
                buf = nbuf;
            }
        }
    }

    const size_t w_stride = static_cast<size_t>(CO) * CI * R;
    float* dst = PART + static_cast<size_t>(sn) * w_stride;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int oc = oc0 + ty * 4 + i;
        if (oc >= CO) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int ic = ic0 + tx * 4 + j;
            if (ic >= CI) continue;
            dst[(static_cast<size_t>(oc) * CI + ic) * R + rr] = acc[i][j];
        }
    }
}

// ============================================================================
// 5b. High-Throughput 128x128x16 Period Conv2d (and Q=1 Conv1d) FWD / dX / dW
//     - Outer-R, Inner-C (ZERO div/mod in inner loop, 100% coalesced S=1 X/dY)
//     - 0-way LDS bank conflict (129-dword stride, ty+i*16 / tx+j*16)
//     - LDS = 16.5 KB -> up to 2 WG/CU (8 waves/SIMD), 0 spills!
//     - Coalesced-N half-warp shuffle double-buffered dW (1 sync/step vs 3!)
// ============================================================================
template <bool HAS_BIAS>
__attribute__((amdgpu_waves_per_eu(4, 8)))
__launch_bounds__(256)
__global__ void rdna2_conv2d_kx1_fwd_128x128x16(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    const __half* __restrict__ BIAS,
    __half* __restrict__ Y,
    int B, int CI, int CO, int H, int Q, int R, int S, int D, int P, int HO
) {
    constexpr int BM = 128, BN = 128, BK = 16, BK2 = 8;
    const int HOQ = HO * Q;
    const int HQ  = H * Q;
    const int N_tot = B * HOQ;
    const int K_tot = CI * R;

    // GROUP_M=8 L2-swizzled block order for high W/X cache reuse!
    const int num_m = gridDim.x;
    const int num_n = gridDim.y;
    const int pid = blockIdx.y * num_m + blockIdx.x;
    constexpr int GROUP_M = 8;
    const int num_in_grp = GROUP_M * num_n;
    const int grp_id = pid / num_in_grp;
    const int first_m = grp_id * GROUP_M;
    const int grp_sz_m = min(num_m - first_m, GROUP_M);
    const int in_grp = pid % num_in_grp;
    const int bm = (first_m + (in_grp % grp_sz_m)) * BM;
    const int bn = (in_grp / grp_sz_m) * BN;
    const int tid = threadIdx.x;
    const int ty = tid >> 4; // 0..15
    const int tx = tid & 15; // 0..15

    alignas(16) __shared__ half2_t As[2][BK2][BM + 4];
    alignas(16) __shared__ half2_t Bs[2][BK2][BN + 4];

    const int b_col = tid & 127;
    const int b_k2_base = (tid >> 7) * 4; // 0 or 4
    const int b_k_off   = b_k2_base * 2;  // 0 or 8
    const int g_pos = bn + b_col;
    const bool pos_valid = (g_pos < N_tot);
    const int g_b  = pos_valid ? (g_pos / HOQ) : 0;
    const int rem  = pos_valid ? (g_pos % HOQ) : 0;
    const int g_oh = rem / Q;
    const int g_q  = rem % Q;
    const size_t x_bq_base = static_cast<size_t>(g_b) * CI * HQ + g_q;

    const int a_row = tid >> 1;           // 0..127 (oc)
    const int a_k2_base = (tid & 1) * 4;  // 0 or 4
    const int a_k_off   = a_k2_base * 2;  // 0 or 8
    const int g_oc = bm + a_row;
    const __half* w_row = (g_oc < CO) ? (W + static_cast<size_t>(g_oc) * K_tot) : nullptr;

    float acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    const int total_steps = (K_tot + BK - 1) / BK;
    if (total_steps <= 0) return;

    half2_t pa[4];
    half2_t pb[4];

    auto load_gmem = [&](int st_idx) {
        const int k0 = st_idx * BK;

        // As: Coalesced 16-byte int4 load along contiguous [CI * R]!
        int ak = k0 + a_k_off;
        if (w_row != nullptr && ak + 7 < K_tot && ((reinterpret_cast<uintptr_t>(w_row + ak) & 15) == 0)) {
            int4 v = *reinterpret_cast<const int4*>(w_row + ak);
            const half2_t* h2 = reinterpret_cast<const half2_t*>(&v);
            pa[0]=h2[0]; pa[1]=h2[1]; pa[2]=h2[2]; pa[3]=h2[3];
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int kk = ak + u * 2;
                __half h0 = (w_row != nullptr && kk < K_tot)     ? w_row[kk]     : __float2half(0.0f);
                __half h1 = (w_row != nullptr && kk + 1 < K_tot) ? w_row[kk + 1] : __float2half(0.0f);
                pa[u] = make_h2(h0, h1);
            }
        }

        // Bs: uniform (ic, rr) across entire warp -> 100% coalesced along n when S==1!
        if (pos_valid) {
            int k_cur = k0 + b_k_off;
            int ic = k_cur / R;
            int rr = k_cur - ic * R;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                __half v0 = __float2half(0.0f), v1 = __float2half(0.0f);
                if (k_cur < K_tot) {
                    int ih = g_oh * S + rr * D - P;
                    if (ih >= 0 && ih < H) v0 = X[x_bq_base + (static_cast<size_t>(ic) * H + ih) * Q];
                }
                ++k_cur; ++rr; if (rr == R) { rr = 0; ++ic; }
                if (k_cur < K_tot) {
                    int ih = g_oh * S + rr * D - P;
                    if (ih >= 0 && ih < H) v1 = X[x_bq_base + (static_cast<size_t>(ic) * H + ih) * Q];
                }
                ++k_cur; ++rr; if (rr == R) { rr = 0; ++ic; }
                pb[u] = make_h2(v0, v1);
            }
        } else {
            half2_t z = zero_h2();
            #pragma unroll
            for (int u = 0; u < 4; ++u) pb[u] = z;
        }
    };

    auto store_lds = [&](int buf) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            As[buf][a_k2_base + u][a_row] = pa[u];
            Bs[buf][b_k2_base + u][b_col] = pb[u];
        }
    };

    load_gmem(0);
    store_lds(0);
    __syncthreads();

    const int a_off0 = ty * 4, a_off1 = ty * 4 + 64;
    const int b_off0 = tx * 4, b_off1 = tx * 4 + 64;

    int buf = 0;
    for (int st = 0; st < total_steps; ++st) {
        int nbuf = buf ^ 1;
        if (st + 1 < total_steps) load_gmem(st + 1);
        __builtin_amdgcn_sched_barrier(0);

        #pragma nounroll
        for (int kk = 0; kk < BK2; ++kk) {
            int4 av0 = *reinterpret_cast<const int4*>(&As[buf][kk][a_off0]);
            int4 av1 = *reinterpret_cast<const int4*>(&As[buf][kk][a_off1]);
            int4 bv0 = *reinterpret_cast<const int4*>(&Bs[buf][kk][b_off0]);
            int4 bv1 = *reinterpret_cast<const int4*>(&Bs[buf][kk][b_off1]);
            const half2_t* ah0 = reinterpret_cast<const half2_t*>(&av0);
            const half2_t* ah1 = reinterpret_cast<const half2_t*>(&av1);
            const half2_t* bh0 = reinterpret_cast<const half2_t*>(&bv0);
            const half2_t* bh1 = reinterpret_cast<const half2_t*>(&bv1);
            half2_t a[8] = {ah0[0], ah0[1], ah0[2], ah0[3], ah1[0], ah1[1], ah1[2], ah1[3]};
            half2_t b[8] = {bh0[0], bh0[1], bh0[2], bh0[3], bh1[0], bh1[1], bh1[2], bh1[3]};
            __builtin_amdgcn_sched_barrier(0);
            mma_8x8_fdot2(acc, a, b);
            __builtin_amdgcn_sched_barrier(0);
        }

        if (st + 1 < total_steps) {
            store_lds(nbuf);
            __syncthreads();
            buf = nbuf;
        }
    }

    const int rows[8] = {
        bm+a_off0+0, bm+a_off0+1, bm+a_off0+2, bm+a_off0+3,
        bm+a_off1+0, bm+a_off1+1, bm+a_off1+2, bm+a_off1+3
    };
    const int cols[8] = {
        bn+b_off0+0, bn+b_off0+1, bn+b_off0+2, bn+b_off0+3,
        bn+b_off1+0, bn+b_off1+1, bn+b_off1+2, bn+b_off1+3
    };
    float bv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) bv[i] = (HAS_BIAS && rows[i] < CO) ? __half2float(BIAS[rows[i]]) : 0.0f;

    int cb[8], crem[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (cols[j] < N_tot) { cb[j] = cols[j] / HOQ; crem[j] = cols[j] % HOQ; }
        else { cb[j] = -1; crem[j] = 0; }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int oc = rows[i];
        if (oc >= CO) continue;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (cb[j] < 0) continue;
            float val = acc[i][j];
            if constexpr (HAS_BIAS) val += bv[i];
            Y[(static_cast<size_t>(cb[j]) * CO + oc) * HOQ + crem[j]] = __float2half(val);
        }
    }
}

__attribute__((amdgpu_waves_per_eu(4, 8)))
__launch_bounds__(256)
__global__ void rdna2_conv2d_kx1_dx_128x128x16(
    const __half* __restrict__ dY,
    const __half* __restrict__ W,
    __half* __restrict__ dX,
    int B, int CI, int CO, int H, int Q, int R, int S, int P, int HO
) {
    constexpr int BM = 128, BN = 128, BK = 16, BK2 = 8;
    const int phase = blockIdx.z;
    if (phase >= H) return;
    const int H_p = (H - 1 - phase) / S + 1;
    const int N_phase = B * H_p * Q;
    const int num_m = gridDim.x;
    const int num_n = gridDim.y;
    const int pid = blockIdx.y * num_m + blockIdx.x;
    constexpr int GROUP_M = 8;
    const int num_in_grp = GROUP_M * num_n;
    const int grp_id = pid / num_in_grp;
    const int first_m = grp_id * GROUP_M;
    const int grp_sz_m = min(num_m - first_m, GROUP_M);
    const int in_grp = pid % num_in_grp;
    const int bm = (first_m + (in_grp % grp_sz_m)) * BM;
    const int bn = (in_grp / grp_sz_m) * BN;
    if (bn >= N_phase) return;

    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;

    const int r_start = ((phase + P) % S + S) % S;
    const int n_valid_r = (r_start < R) ? ((R - 1 - r_start) / S + 1) : 0;

    const int HPQ = H_p * Q;
    const int HOQ = HO * Q;
    const int HQ  = H * Q;

    float acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    const int n_oc_blk = (CO + BK - 1) / BK;
    const int total_steps = n_valid_r * n_oc_blk;

    if (total_steps > 0) {
        __shared__ half2_t As[2][BK2][BM + 4];
        __shared__ half2_t Bs[2][BK2][BN + 4];

        const int b_col = tid & 127;
        const int b_k2_base = (tid >> 7) * 4;
        const int g_pos = bn + b_col;
        const bool pos_valid = (g_pos < N_phase);
        const int g_b  = pos_valid ? (g_pos / HPQ) : 0;
        const int rem  = pos_valid ? (g_pos % HPQ) : 0;
        const int g_ip = rem / Q;
        const int g_q  = rem % Q;
        const int g_ih = g_ip * S + phase;
        const size_t dy_bq_base = static_cast<size_t>(g_b) * CO * HOQ + g_q;

        // Coalesced W load for dX: 16 threads in a half-warp share the SAME oc and read consecutive ic!
        // Lanes 0..15 hold even oc, lanes 16..31 hold odd oc -> __shfl_xor(val, 16, 32) packs half2!
        const int a_oc_loc  = tid >> 4;        // 0..15
        const int a_ic_base = (tid & 15) * 8;  // 0, 8, ..., 120
        const int a_k2_dst  = a_oc_loc >> 1;   // 0..7
        const bool a_is_even = ((a_oc_loc & 1) == 0);

        uint16_t ha[8];
        half2_t pb[4];

        auto load_gmem = [&](int st_idx) {
            int r_idx = st_idx / n_oc_blk;
            int ob    = st_idx - r_idx * n_oc_blk;
            int rr    = r_start + r_idx * S;
            int oc0   = ob * BK;

            int g_oc = oc0 + a_oc_loc;
            if (g_oc < CO) {
                int ic_cur = bm + a_ic_base;
                const __half* wp = W + (static_cast<size_t>(g_oc) * CI + ic_cur) * R + rr;
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    __half v = (ic_cur + u < CI) ? wp[static_cast<size_t>(u) * R] : __float2half(0.0f);
                    ha[u] = __half_as_ushort(v);
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) ha[u] = 0;
            }

            int num = g_ih + P - rr;
            int oh = num / S;
            if (pos_valid && num >= 0 && oh >= 0 && oh < HO) {
                int oc_cur = oc0 + b_k2_base * 2;
                const __half* dp = dY + dy_bq_base + static_cast<size_t>(oh) * Q + static_cast<size_t>(oc_cur) * HOQ;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    __half v0 = (oc_cur < CO)     ? dp[0]   : __float2half(0.0f);
                    __half v1 = (oc_cur + 1 < CO) ? dp[HOQ] : __float2half(0.0f);
                    pb[u] = make_h2(v0, v1);
                    oc_cur += 2;
                    dp += 2 * HOQ;
                }
            } else {
                half2_t z = zero_h2();
                #pragma unroll
                for (int u = 0; u < 4; ++u) pb[u] = z;
            }
        };

        auto store_lds = [&](int buf) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                uint32_t me = ha[u];
                uint32_t ot = __shfl_xor(me, 16, 32);
                if (a_is_even) {
                    uint32_t pk = (me & 0xFFFFu) | (ot << 16);
                    As[buf][a_k2_dst][a_ic_base + u] = *reinterpret_cast<const half2_t*>(&pk);
                }
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                Bs[buf][b_k2_base + u][b_col] = pb[u];
            }
        };

        load_gmem(0);
        store_lds(0);
        __syncthreads();

        const int a_off0 = ty * 4, a_off1 = ty * 4 + 64;
        const int b_off0 = tx * 4, b_off1 = tx * 4 + 64;
        int buf = 0;
        for (int st = 0; st < total_steps; ++st) {
            int nbuf = buf ^ 1;
            if (st + 1 < total_steps) load_gmem(st + 1);
            __builtin_amdgcn_sched_barrier(0);

            #pragma nounroll
            for (int kk = 0; kk < BK2; ++kk) {
                int4 av0 = *reinterpret_cast<const int4*>(&As[buf][kk][a_off0]);
                int4 av1 = *reinterpret_cast<const int4*>(&As[buf][kk][a_off1]);
                int4 bv0 = *reinterpret_cast<const int4*>(&Bs[buf][kk][b_off0]);
                int4 bv1 = *reinterpret_cast<const int4*>(&Bs[buf][kk][b_off1]);
                const half2_t* ah0 = reinterpret_cast<const half2_t*>(&av0);
                const half2_t* ah1 = reinterpret_cast<const half2_t*>(&av1);
                const half2_t* bh0 = reinterpret_cast<const half2_t*>(&bv0);
                const half2_t* bh1 = reinterpret_cast<const half2_t*>(&bv1);
                half2_t a[8] = {ah0[0], ah0[1], ah0[2], ah0[3], ah1[0], ah1[1], ah1[2], ah1[3]};
                half2_t b[8] = {bh0[0], bh0[1], bh0[2], bh0[3], bh1[0], bh1[1], bh1[2], bh1[3]};
                __builtin_amdgcn_sched_barrier(0);
                mma_8x8_fdot2(acc, a, b);
                __builtin_amdgcn_sched_barrier(0);
            }

            if (st + 1 < total_steps) {
                store_lds(nbuf);
                __syncthreads();
                buf = nbuf;
            }
        }
    }

    const int a_off0 = ty * 4, a_off1 = ty * 4 + 64;
    const int b_off0 = tx * 4, b_off1 = tx * 4 + 64;
    const int rows[8] = {
        bm+a_off0+0, bm+a_off0+1, bm+a_off0+2, bm+a_off0+3,
        bm+a_off1+0, bm+a_off1+1, bm+a_off1+2, bm+a_off1+3
    };
    const int cols[8] = {
        bn+b_off0+0, bn+b_off0+1, bn+b_off0+2, bn+b_off0+3,
        bn+b_off1+0, bn+b_off1+1, bn+b_off1+2, bn+b_off1+3
    };
    int cb[8], cihq[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int col = cols[j];
        if (col < N_phase) {
            int g_b = col / HPQ;
            int rem = col % HPQ;
            int ih = (rem / Q) * S + phase;
            int q  = rem % Q;
            cb[j] = g_b;
            cihq[j] = ih * Q + q;
        } else {
            cb[j] = -1; cihq[j] = 0;
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int ic = rows[i];
        if (ic >= CI) continue;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (cb[j] < 0) continue;
            dX[(static_cast<size_t>(cb[j]) * CI + ic) * HQ + cihq[j]] = __float2half(acc[i][j]);
        }
    }
}

template <bool DIRECT_FP16>
__attribute__((amdgpu_waves_per_eu(4, 8)))
__launch_bounds__(256)
__global__ void rdna2_conv2d_kx1_dw_128x128x16_partial(
    const __half* __restrict__ X,
    const __half* __restrict__ dY,
    float* __restrict__ PART,
    __half* __restrict__ DW,
    int B, int CI, int CO, int H, int Q, int R, int S, int P, int HO, int split_n,
    uint32_t hoq_mult, int hoq_sh, uint32_t q_mult, int q_sh
) {
    constexpr int BM = 128, BN = 128, BK = 16, BK2 = 8;
    const int n_oc = (CO + BM - 1) / BM;
    const int pid = blockIdx.x;
    const int oc0 = (pid % n_oc) * BM;
    const int ic0 = (pid / n_oc) * BN;
    const int rr  = blockIdx.y;
    const int sn  = blockIdx.z;

    const int HOQ = HO * Q;
    const int HQ  = H * Q;
    const int N_tot = B * HOQ;
    const int chunks_total = (N_tot + BK - 1) / BK;
    const int chunks_per = (chunks_total + split_n - 1) / split_n;
    const int c_start = sn * chunks_per;
    const int c_end = min(c_start + chunks_per, chunks_total);

    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;

    __shared__ half2_t As[2][BK2][BM + 1];
    __shared__ half2_t Bs[2][BK2][BN + 1];

    float acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    if (c_start < c_end) {
        // Half-warp coalesced load: 16 consecutive n positions per half-warp!
        const int k_loc = tid & 15;
        const int ch_grp = tid >> 4; // 0..15 -> 8 channels each
        const int ch_base = ch_grp * 8;
        const int k2_dst = k_loc >> 1;
        const bool is_even = ((k_loc & 1) == 0);

        uint16_t ha[8], hb[8];

        auto load_gmem = [&](int c_idx) {
            int n = c_idx * BK + k_loc;
            if (n < N_tot) {
                int b   = fast_div_u32(n, HOQ, hoq_mult, hoq_sh);
                int rem = n - b * HOQ;
                int oh  = fast_div_u32(rem, Q, q_mult, q_sh);
                int q   = rem - oh * Q;
                int ih  = oh * S + rr - P;

                const __half* dp = dY + (static_cast<size_t>(b) * CO + oc0 + ch_base) * HOQ + rem;
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    int g_oc = oc0 + ch_base + u;
                    __half v = (g_oc < CO) ? dp[static_cast<size_t>(u) * HOQ] : __float2half(0.0f);
                    ha[u] = __half_as_ushort(v);
                }
                if (ih >= 0 && ih < H) {
                    const __half* xp = X + (static_cast<size_t>(b) * CI + ic0 + ch_base) * HQ + (ih * Q + q);
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        int g_ic = ic0 + ch_base + u;
                        __half v = (g_ic < CI) ? xp[static_cast<size_t>(u) * HQ] : __float2half(0.0f);
                        hb[u] = __half_as_ushort(v);
                    }
                } else {
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) hb[u] = 0;
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) { ha[u] = 0; hb[u] = 0; }
            }
        };

        auto store_lds = [&](int buf) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                uint32_t a_me = ha[u];
                uint32_t a_ot = __shfl_xor(a_me, 1, 32);
                uint32_t b_me = hb[u];
                uint32_t b_ot = __shfl_xor(b_me, 1, 32);
                if (is_even) {
                    uint32_t pa_u = (a_me & 0xFFFFu) | (a_ot << 16);
                    uint32_t pb_u = (b_me & 0xFFFFu) | (b_ot << 16);
                    As[buf][k2_dst][ch_base + u] = *reinterpret_cast<const half2_t*>(&pa_u);
                    Bs[buf][k2_dst][ch_base + u] = *reinterpret_cast<const half2_t*>(&pb_u);
                }
            }
        };

        load_gmem(c_start);
        store_lds(0);
        __syncthreads();

        int buf = 0;
        for (int ci = c_start; ci < c_end; ++ci) {
            int nbuf = buf ^ 1;
            if (ci + 1 < c_end) load_gmem(ci + 1);
            __builtin_amdgcn_sched_barrier(0);

            #pragma nounroll
            for (int kk = 0; kk < BK2; ++kk) {
                half2_t b0=Bs[buf][kk][tx+0],  b1=Bs[buf][kk][tx+16], b2=Bs[buf][kk][tx+32], b3=Bs[buf][kk][tx+48];
                half2_t b4=Bs[buf][kk][tx+64], b5=Bs[buf][kk][tx+80], b6=Bs[buf][kk][tx+96], b7=Bs[buf][kk][tx+112];
                half2_t a0=As[buf][kk][ty+0],  a1=As[buf][kk][ty+16], a2=As[buf][kk][ty+32], a3=As[buf][kk][ty+48];
                __builtin_amdgcn_sched_barrier(0);
                acc[0][0]=fdot2_f16(a0,b0,acc[0][0]); acc[0][1]=fdot2_f16(a0,b1,acc[0][1]); acc[0][2]=fdot2_f16(a0,b2,acc[0][2]); acc[0][3]=fdot2_f16(a0,b3,acc[0][3]);
                acc[0][4]=fdot2_f16(a0,b4,acc[0][4]); acc[0][5]=fdot2_f16(a0,b5,acc[0][5]); acc[0][6]=fdot2_f16(a0,b6,acc[0][6]); acc[0][7]=fdot2_f16(a0,b7,acc[0][7]);
                acc[1][0]=fdot2_f16(a1,b0,acc[1][0]); acc[1][1]=fdot2_f16(a1,b1,acc[1][1]); acc[1][2]=fdot2_f16(a1,b2,acc[1][2]); acc[1][3]=fdot2_f16(a1,b3,acc[1][3]);
                acc[1][4]=fdot2_f16(a1,b4,acc[1][4]); acc[1][5]=fdot2_f16(a1,b5,acc[1][5]); acc[1][6]=fdot2_f16(a1,b6,acc[1][6]); acc[1][7]=fdot2_f16(a1,b7,acc[1][7]);
                acc[2][0]=fdot2_f16(a2,b0,acc[2][0]); acc[2][1]=fdot2_f16(a2,b1,acc[2][1]); acc[2][2]=fdot2_f16(a2,b2,acc[2][2]); acc[2][3]=fdot2_f16(a2,b3,acc[2][3]);
                acc[2][4]=fdot2_f16(a2,b4,acc[2][4]); acc[2][5]=fdot2_f16(a2,b5,acc[2][5]); acc[2][6]=fdot2_f16(a2,b6,acc[2][6]); acc[2][7]=fdot2_f16(a2,b7,acc[2][7]);
                acc[3][0]=fdot2_f16(a3,b0,acc[3][0]); acc[3][1]=fdot2_f16(a3,b1,acc[3][1]); acc[3][2]=fdot2_f16(a3,b2,acc[3][2]); acc[3][3]=fdot2_f16(a3,b3,acc[3][3]);
                acc[3][4]=fdot2_f16(a3,b4,acc[3][4]); acc[3][5]=fdot2_f16(a3,b5,acc[3][5]); acc[3][6]=fdot2_f16(a3,b6,acc[3][6]); acc[3][7]=fdot2_f16(a3,b7,acc[3][7]);

                half2_t a4=As[buf][kk][ty+64], a5=As[buf][kk][ty+80], a6=As[buf][kk][ty+96], a7=As[buf][kk][ty+112];
                __builtin_amdgcn_sched_barrier(0);
                acc[4][0]=fdot2_f16(a4,b0,acc[4][0]); acc[4][1]=fdot2_f16(a4,b1,acc[4][1]); acc[4][2]=fdot2_f16(a4,b2,acc[4][2]); acc[4][3]=fdot2_f16(a4,b3,acc[4][3]);
                acc[4][4]=fdot2_f16(a4,b4,acc[4][4]); acc[4][5]=fdot2_f16(a4,b5,acc[4][5]); acc[4][6]=fdot2_f16(a4,b6,acc[4][6]); acc[4][7]=fdot2_f16(a4,b7,acc[4][7]);
                acc[5][0]=fdot2_f16(a5,b0,acc[5][0]); acc[5][1]=fdot2_f16(a5,b1,acc[5][1]); acc[5][2]=fdot2_f16(a5,b2,acc[5][2]); acc[5][3]=fdot2_f16(a5,b3,acc[5][3]);
                acc[5][4]=fdot2_f16(a5,b4,acc[5][4]); acc[5][5]=fdot2_f16(a5,b5,acc[5][5]); acc[5][6]=fdot2_f16(a5,b6,acc[5][6]); acc[5][7]=fdot2_f16(a5,b7,acc[5][7]);
                acc[6][0]=fdot2_f16(a6,b0,acc[6][0]); acc[6][1]=fdot2_f16(a6,b1,acc[6][1]); acc[6][2]=fdot2_f16(a6,b2,acc[6][2]); acc[6][3]=fdot2_f16(a6,b3,acc[6][3]);
                acc[6][4]=fdot2_f16(a6,b4,acc[6][4]); acc[6][5]=fdot2_f16(a6,b5,acc[6][5]); acc[6][6]=fdot2_f16(a6,b6,acc[6][6]); acc[6][7]=fdot2_f16(a6,b7,acc[6][7]);
                acc[7][0]=fdot2_f16(a7,b0,acc[7][0]); acc[7][1]=fdot2_f16(a7,b1,acc[7][1]); acc[7][2]=fdot2_f16(a7,b2,acc[7][2]); acc[7][3]=fdot2_f16(a7,b3,acc[7][3]);
                acc[7][4]=fdot2_f16(a7,b4,acc[7][4]); acc[7][5]=fdot2_f16(a7,b5,acc[7][5]); acc[7][6]=fdot2_f16(a7,b6,acc[7][6]); acc[7][7]=fdot2_f16(a7,b7,acc[7][7]);
                __builtin_amdgcn_sched_barrier(0);
            }

            if (ci + 1 < c_end) {
                store_lds(nbuf);
                __syncthreads();
                buf = nbuf;
            }
        }
    }

    if constexpr (DIRECT_FP16) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int oc = oc0 + ty + i * 16;
            if (oc >= CO) continue;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int ic = ic0 + tx + j * 16;
                if (ic >= CI) continue;
                DW[(static_cast<size_t>(oc) * CI + ic) * R + rr] = __float2half(acc[i][j]);
            }
        }
    } else {
        const size_t w_stride = static_cast<size_t>(CO) * CI * R;
        float* dst = PART + static_cast<size_t>(sn) * w_stride;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int oc = oc0 + ty + i * 16;
            if (oc >= CO) continue;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int ic = ic0 + tx + j * 16;
                if (ic >= CI) continue;
                dst[(static_cast<size_t>(oc) * CI + ic) * R + rr] = acc[i][j];
            }
        }
    }
}

// ============================================================================
// 5b-2. High-Occupancy 128x64x32 C2D FWD & dX (2+ WG/CU on 80 CU for N=1280..1480!)
//       Eliminates the 80-block 1-WG/CU barrier stall and 88-block tail wave!
// ============================================================================
template <bool HAS_BIAS>
__attribute__((amdgpu_waves_per_eu(6, 8)))
__launch_bounds__(256)
__global__ void rdna2_conv2d_kx1_fwd_128x64x32(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    const __half* __restrict__ BIAS,
    __half* __restrict__ Y,
    int B, int CI, int CO, int H, int Q, int R, int S, int D, int P, int HO
) {
    constexpr int BM = 128, BN = 64, BK = 32, BK2 = 16;
    const int HOQ = HO * Q;
    const int HQ  = H * Q;
    const int N_tot = B * HOQ;
    const int K_tot = CI * R;

    const int num_m = gridDim.x;
    const int num_n = gridDim.y;
    const int pid = blockIdx.y * num_m + blockIdx.x;
    constexpr int GROUP_M = 8;
    const int num_in_grp = GROUP_M * num_n;
    const int grp_id = pid / num_in_grp;
    const int first_m = grp_id * GROUP_M;
    const int grp_sz_m = min(num_m - first_m, GROUP_M);
    const int in_grp = pid % num_in_grp;
    const int bm = (first_m + (in_grp % grp_sz_m)) * BM;
    const int bn = (in_grp / grp_sz_m) * BN;

    const int tid = threadIdx.x;
    const int ty = tid >> 4; // 0..15 -> 8 rows (ty*4, ty*4+64)
    const int tx = tid & 15; // 0..15 -> 4 cols (tx*4)

    alignas(16) __shared__ half2_t As[2][BK2][BM + 4];
    alignas(16) __shared__ half2_t Bs[2][BK2][BN + 4];

    // B load: 64 cols x 32 K = 2048 half -> 8 half (4 half2) per thread!
    const int b_col = tid & 63;            // 0..63
    const int b_k2_base = (tid >> 6) * 4;  // 0, 4, 8, 12
    const int b_k_off   = b_k2_base * 2;   // 0, 8, 16, 24
    const int g_pos = bn + b_col;
    const bool pos_valid = (g_pos < N_tot);
    const int g_b  = pos_valid ? (g_pos / HOQ) : 0;
    const int rem  = pos_valid ? (g_pos % HOQ) : 0;
    const int g_oh = rem / Q;
    const int g_q  = rem % Q;
    const size_t x_bq_base = static_cast<size_t>(g_b) * CI * HQ + g_q;

    // A load: 128 rows x 32 K = 4096 half = 512 int4 -> 2 int4 per thread!
    const int a_row0 = tid >> 2;           // 0..63 (plus +64)
    const int a_k2_base = (tid & 3) * 4;   // 0, 4, 8, 12
    const int a_k_off   = a_k2_base * 2;   // 0, 8, 16, 24
    const __half* w_row0 = (bm + a_row0 < CO)      ? (W + static_cast<size_t>(bm + a_row0) * K_tot) : nullptr;
    const __half* w_row1 = (bm + a_row0 + 64 < CO) ? (W + static_cast<size_t>(bm + a_row0 + 64) * K_tot) : nullptr;

    float acc[8][4];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    const int total_steps = (K_tot + BK - 1) / BK;
    if (total_steps <= 0) return;

    half2_t pa0[4], pa1[4], pb[4];

    auto load_w_chunk = [&](const __half* wr, int ak, half2_t dst[4]) {
        if (wr != nullptr && ak + 7 < K_tot && ((reinterpret_cast<uintptr_t>(wr + ak) & 15) == 0)) {
            int4 v = *reinterpret_cast<const int4*>(wr + ak);
            const half2_t* h2 = reinterpret_cast<const half2_t*>(&v);
            dst[0]=h2[0]; dst[1]=h2[1]; dst[2]=h2[2]; dst[3]=h2[3];
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int kk = ak + u * 2;
                __half h0 = (wr != nullptr && kk < K_tot)     ? wr[kk]     : __float2half(0.0f);
                __half h1 = (wr != nullptr && kk + 1 < K_tot) ? wr[kk + 1] : __float2half(0.0f);
                dst[u] = make_h2(h0, h1);
            }
        }
    };

    auto load_gmem = [&](int st_idx) {
        int k0 = st_idx * BK;
        int ak = k0 + a_k_off;
        load_w_chunk(w_row0, ak, pa0);
        load_w_chunk(w_row1, ak, pa1);
        if (pos_valid) {
            int k_cur = k0 + b_k_off;
            int ic = k_cur / R;
            int rr = k_cur - ic * R;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                __half v0 = __float2half(0.0f), v1 = __float2half(0.0f);
                if (k_cur < K_tot) {
                    int ih = g_oh * S + rr * D - P;
                    if (ih >= 0 && ih < H) v0 = X[x_bq_base + (static_cast<size_t>(ic) * H + ih) * Q];
                }
                ++k_cur; ++rr; if (rr == R) { rr = 0; ++ic; }
                if (k_cur < K_tot) {
                    int ih = g_oh * S + rr * D - P;
                    if (ih >= 0 && ih < H) v1 = X[x_bq_base + (static_cast<size_t>(ic) * H + ih) * Q];
                }
                ++k_cur; ++rr; if (rr == R) { rr = 0; ++ic; }
                pb[u] = make_h2(v0, v1);
            }
        } else {
            half2_t z = zero_h2();
            #pragma unroll
            for (int u = 0; u < 4; ++u) pb[u] = z;
        }
    };

    auto store_lds = [&](int buf) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            As[buf][a_k2_base + u][a_row0]      = pa0[u];
            As[buf][a_k2_base + u][a_row0 + 64] = pa1[u];
            Bs[buf][b_k2_base + u][b_col]       = pb[u];
        }
    };

    load_gmem(0);
    store_lds(0);
    __syncthreads();

    const int a_off0 = ty * 4, a_off1 = ty * 4 + 64;
    const int b_off  = tx * 4;
    int buf = 0;
    for (int st = 0; st < total_steps; ++st) {
        int nbuf = buf ^ 1;
        if (st + 1 < total_steps) load_gmem(st + 1);
        __builtin_amdgcn_sched_barrier(0);

        #pragma nounroll
        for (int kk = 0; kk < BK2; ++kk) {
            int4 av0 = *reinterpret_cast<const int4*>(&As[buf][kk][a_off0]);
            int4 av1 = *reinterpret_cast<const int4*>(&As[buf][kk][a_off1]);
            int4 bv0 = *reinterpret_cast<const int4*>(&Bs[buf][kk][b_off]);
            const half2_t* ah0 = reinterpret_cast<const half2_t*>(&av0);
            const half2_t* ah1 = reinterpret_cast<const half2_t*>(&av1);
            const half2_t* b   = reinterpret_cast<const half2_t*>(&bv0);
            half2_t a[8] = {ah0[0], ah0[1], ah0[2], ah0[3], ah1[0], ah1[1], ah1[2], ah1[3]};
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i][0] = fdot2_f16(a[i], b[0], acc[i][0]);
                acc[i][1] = fdot2_f16(a[i], b[1], acc[i][1]);
                acc[i][2] = fdot2_f16(a[i], b[2], acc[i][2]);
                acc[i][3] = fdot2_f16(a[i], b[3], acc[i][3]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }

        if (st + 1 < total_steps) {
            store_lds(nbuf);
            __syncthreads();
            buf = nbuf;
        }
    }

    const int rows[8] = {
        bm+a_off0+0, bm+a_off0+1, bm+a_off0+2, bm+a_off0+3,
        bm+a_off1+0, bm+a_off1+1, bm+a_off1+2, bm+a_off1+3
    };
    float bv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) bv[i] = (HAS_BIAS && rows[i] < CO) ? __half2float(BIAS[rows[i]]) : 0.0f;

    int cb[4], crem[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int col = bn + b_off + j;
        if (col < N_tot) { cb[j] = col / HOQ; crem[j] = col % HOQ; }
        else { cb[j] = -1; crem[j] = 0; }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int oc = rows[i];
        if (oc >= CO) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (cb[j] < 0) continue;
            float val = acc[i][j];
            if constexpr (HAS_BIAS) val += bv[i];
            Y[(static_cast<size_t>(cb[j]) * CO + oc) * HOQ + crem[j]] = __float2half(val);
        }
    }
}

__attribute__((amdgpu_waves_per_eu(6, 8)))
__launch_bounds__(256)
__global__ void rdna2_conv2d_kx1_dx_128x64x32(
    const __half* __restrict__ dY,
    const __half* __restrict__ W,
    __half* __restrict__ dX,
    int B, int CI, int CO, int H, int Q, int R, int S, int P, int HO
) {
    constexpr int BM = 128, BN = 64, BK = 32, BK2 = 16;
    const int phase = blockIdx.z;
    if (phase >= H) return;
    const int H_p = (H - 1 - phase) / S + 1;
    const int N_phase = B * H_p * Q;
    const int num_m = gridDim.x;
    const int num_n = gridDim.y;
    const int pid = blockIdx.y * num_m + blockIdx.x;
    constexpr int GROUP_M = 8;
    const int num_in_grp = GROUP_M * num_n;
    const int grp_id = pid / num_in_grp;
    const int first_m = grp_id * GROUP_M;
    const int grp_sz_m = min(num_m - first_m, GROUP_M);
    const int in_grp = pid % num_in_grp;
    const int bm = (first_m + (in_grp % grp_sz_m)) * BM;
    const int bn = (in_grp / grp_sz_m) * BN;
    if (bn >= N_phase) return;

    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;

    const int r_start = ((phase + P) % S + S) % S;
    const int n_valid_r = (r_start < R) ? ((R - 1 - r_start) / S + 1) : 0;

    const int HPQ = H_p * Q;
    const int HOQ = HO * Q;
    const int HQ  = H * Q;

    float acc[8][4];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    const int n_oc_blk = (CO + BK - 1) / BK;
    const int total_steps = n_valid_r * n_oc_blk;

    if (total_steps > 0) {
        __shared__ half2_t As[2][BK2][BM + 4];
        __shared__ half2_t Bs[2][BK2][BN + 4];

        const int b_col = tid & 63;
        const int b_k2_base = (tid >> 6) * 4; // 0, 4, 8, 12
        const int g_pos = bn + b_col;
        const bool pos_valid = (g_pos < N_phase);
        const int g_b  = pos_valid ? (g_pos / HPQ) : 0;
        const int rem  = pos_valid ? (g_pos % HPQ) : 0;
        const int g_ip = rem / Q;
        const int g_q  = rem % Q;
        const int g_ih = g_ip * S + phase;
        const size_t dy_bq_base = static_cast<size_t>(g_b) * CO * HOQ + g_q;

        // A load: 128 ic x 32 oc = 4096 half -> 16 half/thr. 8 warps, each warp reads 4 oc x 128 ic!
        // Half-warp (16 lanes) shares same oc, reads 8 consecutive ic -> shuffle(16) packs 2 oc!
        // Simpler: tid>>4 = 0..15 -> 16 oc_half_pairs; pass 0 reads oc = (tid>>4), pass 1 reads oc = (tid>>4)+16!
        const int a_oc0 = tid >> 4;            // 0..15
        const int a_ic_base = (tid & 15) * 8;  // 0..120
        const int a_k2_0 = a_oc0 >> 1;         // 0..7
        const bool a_is_even = ((a_oc0 & 1) == 0);

        uint16_t ha0[8], ha1[8];
        half2_t pb[4];

        auto load_gmem = [&](int st_idx) {
            int r_idx = st_idx / n_oc_blk;
            int ob    = st_idx - r_idx * n_oc_blk;
            int rr    = r_start + r_idx * S;
            int oc0   = ob * BK;

            int g_oc0 = oc0 + a_oc0;
            if (g_oc0 < CO) {
                int ic_cur = bm + a_ic_base;
                const __half* wp = W + (static_cast<size_t>(g_oc0) * CI + ic_cur) * R + rr;
                #pragma unroll
                for (int u = 0; u < 8; ++u)
                    ha0[u] = (ic_cur + u < CI) ? __half_as_ushort(wp[static_cast<size_t>(u) * R]) : 0;
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) ha0[u] = 0;
            }
            int g_oc1 = g_oc0 + 16;
            if (g_oc1 < CO) {
                int ic_cur = bm + a_ic_base;
                const __half* wp = W + (static_cast<size_t>(g_oc1) * CI + ic_cur) * R + rr;
                #pragma unroll
                for (int u = 0; u < 8; ++u)
                    ha1[u] = (ic_cur + u < CI) ? __half_as_ushort(wp[static_cast<size_t>(u) * R]) : 0;
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) ha1[u] = 0;
            }

            int num = g_ih + P - rr;
            int oh = num / S;
            if (pos_valid && num >= 0 && oh >= 0 && oh < HO) {
                int oc_cur = oc0 + b_k2_base * 2;
                const __half* dp = dY + dy_bq_base + static_cast<size_t>(oh) * Q + static_cast<size_t>(oc_cur) * HOQ;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    __half v0 = (oc_cur < CO)     ? dp[0]   : __float2half(0.0f);
                    __half v1 = (oc_cur + 1 < CO) ? dp[HOQ] : __float2half(0.0f);
                    pb[u] = make_h2(v0, v1);
                    oc_cur += 2;
                    dp += 2 * HOQ;
                }
            } else {
                half2_t z = zero_h2();
                #pragma unroll
                for (int u = 0; u < 4; ++u) pb[u] = z;
            }
        };

        auto store_lds = [&](int buf) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                uint32_t m0 = ha0[u], o0 = __shfl_xor(m0, 16, 32);
                uint32_t m1 = ha1[u], o1 = __shfl_xor(m1, 16, 32);
                if (a_is_even) {
                    uint32_t p0 = (m0 & 0xFFFFu) | (o0 << 16);
                    uint32_t p1 = (m1 & 0xFFFFu) | (o1 << 16);
                    As[buf][a_k2_0][a_ic_base + u]     = *reinterpret_cast<const half2_t*>(&p0);
                    As[buf][a_k2_0 + 8][a_ic_base + u] = *reinterpret_cast<const half2_t*>(&p1);
                }
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) Bs[buf][b_k2_base + u][b_col] = pb[u];
        };

        load_gmem(0);
        store_lds(0);
        __syncthreads();

        const int a_off0 = ty * 4, a_off1 = ty * 4 + 64;
        const int b_off  = tx * 4;
        int buf = 0;
        for (int st = 0; st < total_steps; ++st) {
            int nbuf = buf ^ 1;
            if (st + 1 < total_steps) load_gmem(st + 1);
            __builtin_amdgcn_sched_barrier(0);

            #pragma nounroll
            for (int kk = 0; kk < BK2; ++kk) {
                int4 av0 = *reinterpret_cast<const int4*>(&As[buf][kk][a_off0]);
                int4 av1 = *reinterpret_cast<const int4*>(&As[buf][kk][a_off1]);
                int4 bv0 = *reinterpret_cast<const int4*>(&Bs[buf][kk][b_off]);
                const half2_t* ah0 = reinterpret_cast<const half2_t*>(&av0);
                const half2_t* ah1 = reinterpret_cast<const half2_t*>(&av1);
                const half2_t* b   = reinterpret_cast<const half2_t*>(&bv0);
                half2_t a[8] = {ah0[0], ah0[1], ah0[2], ah0[3], ah1[0], ah1[1], ah1[2], ah1[3]};
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[i][0] = fdot2_f16(a[i], b[0], acc[i][0]);
                    acc[i][1] = fdot2_f16(a[i], b[1], acc[i][1]);
                    acc[i][2] = fdot2_f16(a[i], b[2], acc[i][2]);
                    acc[i][3] = fdot2_f16(a[i], b[3], acc[i][3]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }

            if (st + 1 < total_steps) {
                store_lds(nbuf);
                __syncthreads();
                buf = nbuf;
            }
        }
    }

    const int a_off0 = ty * 4, a_off1 = ty * 4 + 64;
    const int b_off  = tx * 4;
    const int rows[8] = {
        bm+a_off0+0, bm+a_off0+1, bm+a_off0+2, bm+a_off0+3,
        bm+a_off1+0, bm+a_off1+1, bm+a_off1+2, bm+a_off1+3
    };
    int cb[4], cihq[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int col = bn + b_off + j;
        if (col < N_phase) {
            int g_b = col / HPQ;
            int rem = col % HPQ;
            int ih = (rem / Q) * S + phase;
            int q  = rem % Q;
            cb[j] = g_b;
            cihq[j] = ih * Q + q;
        } else {
            cb[j] = -1; cihq[j] = 0;
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int ic = rows[i];
        if (ic >= CI) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (cb[j] < 0) continue;
            dX[(static_cast<size_t>(cb[j]) * CI + ic) * HQ + cihq[j]] = __float2half(acc[i][j]);
        }
    }
}

// ============================================================================
// 5c. Grouped Conv1d (DiscriminatorS: G=4,16,64,256, CI_g<=4, CO_g<=16, K<=48, S=4)
//     Direct LDS-resident FWD / dX + coalesced warp-reduce dW (ZERO Im2Col!)
// ============================================================================
template <bool HAS_BIAS>
__launch_bounds__(256)
__global__ void rdna2_gconv1d_ci4_fwd(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    const __half* __restrict__ BIAS,
    __half* __restrict__ Y,
    int B, int CI, int CO, int TI, int TO, int K, int S, int P, int G
) {
    const int ci_g = CI / G;
    const int co_g = CO / G;
    const int bt = blockIdx.x * 64;
    const int g  = blockIdx.y;
    const int b  = blockIdx.z;
    const int tid = threadIdx.x;

    // Max tile: S<=4, K<=48 -> L_x = 63*4 + 48 = 300 <= 304; W = 16*4*48 = 3072
    __shared__ __half Xs[4][304];
    __shared__ __half Ws[3072];

    const int L_x = 63 * S + K;
    const int t_in0 = bt * S - P;
    const size_t x_bg = (static_cast<size_t>(b) * CI + g * ci_g) * TI;
    for (int idx = tid; idx < ci_g * L_x; idx += 256) {
        int ic = idx / L_x;
        int lx = idx - ic * L_x;
        int ti = t_in0 + lx;
        Xs[ic][lx] = (ti >= 0 && ti < TI) ? X[x_bg + static_cast<size_t>(ic) * TI + ti] : __float2half(0.0f);
    }
    const int w_cnt = co_g * ci_g * K;
    const __half* wg = W + static_cast<size_t>(g) * w_cnt;
    for (int idx = tid; idx < w_cnt; idx += 256) Ws[idx] = wg[idx];
    __syncthreads();

    const int t_loc = tid & 63;
    const int g_to  = bt + t_loc;
    if (g_to >= TO) return;
    const int oc_base = (tid >> 6) * 4;
    const size_t y_bg = (static_cast<size_t>(b) * CO + g * co_g) * TO;

    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        int oc = oc_base + u;
        if (oc >= co_g) break;
        float acc = HAS_BIAS ? __half2float(BIAS[g * co_g + oc]) : 0.0f;
        const __half* wo = Ws + (oc * ci_g) * K;
        for (int ic = 0; ic < ci_g; ++ic) {
            const __half* xrow = &Xs[ic][t_loc * S];
            const __half* wrow = wo + ic * K;
            int r = 0;
            for (; r + 1 < K; r += 2) {
                half2_t xv = make_h2(xrow[r], xrow[r + 1]);
                half2_t wv = make_h2(wrow[r], wrow[r + 1]);
                acc = fdot2_f16(xv, wv, acc);
            }
            if (r < K) acc += __half2float(xrow[r]) * __half2float(wrow[r]);
        }
        Y[y_bg + static_cast<size_t>(oc) * TO + g_to] = __float2half(acc);
    }
}

__launch_bounds__(256)
__global__ void rdna2_gconv1d_ci4_dx(
    const __half* __restrict__ dY,
    const __half* __restrict__ W,
    __half* __restrict__ dX,
    int B, int CI, int CO, int TI, int TO, int K, int S, int P, int G
) {
    const int ci_g = CI / G;
    const int co_g = CO / G;
    const int bt = blockIdx.x * 64;
    const int g  = blockIdx.y;
    const int b  = blockIdx.z;
    const int tid = threadIdx.x;

    // Max dY slice needed for 64 inputs: (63 + K)/S + 2 <= 32
    __shared__ __half dYs[16][40];
    __shared__ __half Ws[3072];

    const int to_min = max(0, (bt + P - (K - 1)) / S);
    const int to_max = min(TO - 1, (bt + 63 + P) / S);
    const int L_y = (to_max >= to_min) ? (to_max - to_min + 1) : 0;

    const size_t dy_bg = (static_cast<size_t>(b) * CO + g * co_g) * TO;
    for (int idx = tid; idx < co_g * L_y; idx += 256) {
        int oc = idx / L_y;
        int ly = idx - oc * L_y;
        dYs[oc][ly] = dY[dy_bg + static_cast<size_t>(oc) * TO + (to_min + ly)];
    }
    const int w_cnt = co_g * ci_g * K;
    const __half* wg = W + static_cast<size_t>(g) * w_cnt;
    for (int idx = tid; idx < w_cnt; idx += 256) Ws[idx] = wg[idx];
    __syncthreads();

    const int t_loc = tid & 63;
    const int ic    = tid >> 6; // 0..3
    const int g_ti  = bt + t_loc;
    if (ic >= ci_g || g_ti >= TI) return;

    float acc = 0.0f;
    const int r_start = ((g_ti + P) % S + S) % S;
    for (int r = r_start; r < K; r += S) {
        int num = g_ti + P - r;
        if (num < 0) continue;
        int to = num / S;
        if (to < to_min || to > to_max) continue;
        int ly = to - to_min;
        for (int oc = 0; oc < co_g; ++oc) {
            acc += __half2float(Ws[(oc * ci_g + ic) * K + r]) * __half2float(dYs[oc][ly]);
        }
    }
    dX[(static_cast<size_t>(b) * CI + g * ci_g + ic) * TI + g_ti] = __float2half(acc);
}

__launch_bounds__(256)
__global__ void rdna2_gconv1d_ci4_dw_partial(
    const __half* __restrict__ X,
    const __half* __restrict__ dY,
    float* __restrict__ PART, // [B*split_t, CO, CI_g, K]
    int B, int CI, int CO, int TI, int TO, int K, int S, int P, int G, int split_t
) {
    const int ci_g = CI / G;
    const int co_g = CO / G;
    const int g  = blockIdx.x;
    const int rr = blockIdx.y;
    const int bs = blockIdx.z;
    const int b  = bs / split_t;
    const int st = bs % split_t;

    const int per = (TO + split_t - 1) / split_t;
    const int t0 = st * per;
    const int t1 = min(t0 + per, TO);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // 0..7 -> handles oc = warp and warp + 8
    const int lane = tid & 31;

    const size_t dy_bg = (static_cast<size_t>(b) * CO + g * co_g) * TO;
    const size_t x_bg  = (static_cast<size_t>(b) * CI + g * ci_g) * TI;
    const size_t w_stride = static_cast<size_t>(CO) * ci_g * K;
    float* dst = PART + static_cast<size_t>(bs) * w_stride;

    for (int oc = warp; oc < co_g; oc += 8) {
        const __half* dy_row = dY + dy_bg + static_cast<size_t>(oc) * TO;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int to = t0 + lane; to < t1; to += 32) {
            int ti = to * S + rr - P;
            if (ti >= 0 && ti < TI) {
                float d = __half2float(dy_row[to]);
                if (ci_g > 0) s0 += d * __half2float(X[x_bg + 0 * TI + ti]);
                if (ci_g > 1) s1 += d * __half2float(X[x_bg + 1 * TI + ti]);
                if (ci_g > 2) s2 += d * __half2float(X[x_bg + 2 * TI + ti]);
                if (ci_g > 3) s3 += d * __half2float(X[x_bg + 3 * TI + ti]);
            }
        }
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) {
            s0 += __shfl_xor(s0, sh, 32);
            s1 += __shfl_xor(s1, sh, 32);
            s2 += __shfl_xor(s2, sh, 32);
            s3 += __shfl_xor(s3, sh, 32);
        }
        if (lane == 0) {
            size_t base = static_cast<size_t>(g * co_g + oc) * ci_g * K + rr;
            if (ci_g > 0) dst[base + 0 * K] = s0;
            if (ci_g > 1) dst[base + 1 * K] = s1;
            if (ci_g > 2) dst[base + 2 * K] = s2;
            if (ci_g > 3) dst[base + 3 * K] = s3;
        }
    }
}

// ============================================================================
// 5d. Ultra-Fast Vectorized Batched Im2Col / 0-Atomic Gather Col2Im / Transpose+Bias / BiasGrad
//     Zero integer div/mod in hot loops (blockIdx.z = b + fast magic div + int4/half2)!
// ============================================================================
__launch_bounds__(256)
__global__ void rdna2_batched_im2col_c1d_vec8(
    const __half* __restrict__ X,   // [B, CI, H]
    __half* __restrict__ COL,       // [CI * R, B * HO]
    int B, int CI, int H, int R, int S, int D, int P, int HO
) {
    const int oh0 = (blockIdx.x * 256 + threadIdx.x) * 8;
    const int ic  = blockIdx.y;
    const int b   = blockIdx.z;
    if (oh0 >= HO || ic >= CI || b >= B) return;

    const size_t N_tot = static_cast<size_t>(B) * HO;
    const __half* x_row = X + (static_cast<size_t>(b) * CI + ic) * H;
    __half* col_ic = COL + static_cast<size_t>(ic) * R * N_tot + static_cast<size_t>(b) * HO + oh0;
    const bool full8 = (oh0 + 7 < HO) && ((N_tot & 7) == 0) && ((reinterpret_cast<uintptr_t>(col_ic) & 15) == 0);
    const bool x_aln = ((reinterpret_cast<uintptr_t>(x_row) & 15) == 0);

    if (full8) {
        if (S == 1) {
            for (int rr = 0; rr < R; ++rr) {
                int ih0 = oh0 + rr * D - P;
                __half* dst = col_ic + static_cast<size_t>(rr) * N_tot;
                if (ih0 >= 0 && ih0 + 7 < H && x_aln && ((ih0 & ~7) + 15 < H)) {
                    __half vals[8];
                    load_8half_aligned_pair(x_row, ih0, vals);
                    *reinterpret_cast<int4*>(dst) = *reinterpret_cast<const int4*>(vals);
                } else if (ih0 >= 0 && ih0 + 7 < H) {
                    uint16_t u[8];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) u[k] = __half_as_ushort(x_row[ih0 + k]);
                    *reinterpret_cast<int4*>(dst) = *reinterpret_cast<const int4*>(u);
                } else {
                    uint16_t u[8];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        int ih = ih0 + k;
                        u[k] = (ih >= 0 && ih < H) ? __half_as_ushort(x_row[ih]) : 0;
                    }
                    *reinterpret_cast<int4*>(dst) = *reinterpret_cast<const int4*>(u);
                }
            }
        } else {
            for (int rr = 0; rr < R; ++rr) {
                int ih0 = oh0 * S + rr * D - P;
                uint16_t u[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int ih = ih0 + k * S;
                    u[k] = (ih >= 0 && ih < H) ? __half_as_ushort(x_row[ih]) : 0;
                }
                *reinterpret_cast<int4*>(col_ic + static_cast<size_t>(rr) * N_tot) = *reinterpret_cast<const int4*>(u);
            }
        }
    } else {
        for (int rr = 0; rr < R; ++rr) {
            __half* dst = col_ic + static_cast<size_t>(rr) * N_tot;
            for (int k = 0; k < 8 && oh0 + k < HO; ++k) {
                int ih = (oh0 + k) * S + rr * D - P;
                dst[k] = (ih >= 0 && ih < H) ? x_row[ih] : __float2half(0.0f);
            }
        }
    }
}

__launch_bounds__(256)
__global__ void rdna2_batched_im2col_c2d_fast(
    const __half* __restrict__ X,   // [B, CI, H, Q]
    __half* __restrict__ COL,       // [CI * R, B * HO * Q]
    int B, int CI, int H, int Q, int R, int S, int D, int P, int HO,
    uint32_t hoq_mult, int hoq_sh, uint32_t q_mult, int q_sh
) {
    const int HOQ = HO * Q;
    const int HQ  = H * Q;
    const int N_tot = B * HOQ;
    const int n  = blockIdx.x * 256 + threadIdx.x;
    const int ic = blockIdx.y;
    if (n >= N_tot || ic >= CI) return;

    const int b   = fast_div_u32(n, HOQ, hoq_mult, hoq_sh);
    const int rem = n - b * HOQ;
    const int oh  = fast_div_u32(rem, Q, q_mult, q_sh);
    const int q   = rem - oh * Q;
    const __half* x_base = X + (static_cast<size_t>(b) * CI + ic) * HQ + q;
    __half* col_base = COL + static_cast<size_t>(ic) * R * N_tot + n;
    const int ih0 = oh * S - P;

    if (R == 5 && D == 1) {
        if (ih0 >= 0 && ih0 + 4 < H) {
            const __half* xp = x_base + static_cast<size_t>(ih0) * Q;
            col_base[0 * static_cast<size_t>(N_tot)] = xp[0 * Q];
            col_base[1 * static_cast<size_t>(N_tot)] = xp[1 * Q];
            col_base[2 * static_cast<size_t>(N_tot)] = xp[2 * Q];
            col_base[3 * static_cast<size_t>(N_tot)] = xp[3 * Q];
            col_base[4 * static_cast<size_t>(N_tot)] = xp[4 * Q];
        } else {
            #pragma unroll
            for (int rr = 0; rr < 5; ++rr) {
                int ih = ih0 + rr;
                col_base[static_cast<size_t>(rr) * N_tot] = (ih >= 0 && ih < H) ? x_base[static_cast<size_t>(ih) * Q] : __float2half(0.0f);
            }
        }
    } else {
        for (int rr = 0; rr < R; ++rr) {
            int ih = ih0 + rr * D;
            col_base[static_cast<size_t>(rr) * N_tot] = (ih >= 0 && ih < H) ? x_base[static_cast<size_t>(ih) * Q] : __float2half(0.0f);
        }
    }
}

__launch_bounds__(256)
__global__ void rdna2_batched_col2im_c1d_vec4(
    const __half* __restrict__ COL, // [CI * R, B * HO]
    __half* __restrict__ dX,        // [B, CI, H]
    int B, int CI, int H, int R, int S, int D, int P, int HO
) {
    const int ih0 = (blockIdx.x * 256 + threadIdx.x) * 4;
    const int ic  = blockIdx.y;
    const int b   = blockIdx.z;
    if (ih0 >= H || ic >= CI || b >= B) return;

    const size_t N_tot = static_cast<size_t>(B) * HO;
    const __half* col_base = COL + static_cast<size_t>(ic) * R * N_tot + static_cast<size_t>(b) * HO;
    __half* dx_dst = dX + (static_cast<size_t>(b) * CI + ic) * H + ih0;
    const bool full4 = (ih0 + 3 < H) && ((reinterpret_cast<uintptr_t>(dx_dst) & 7) == 0);

    if (S == 1 && full4) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int rr = 0; rr < R; ++rr) {
            int oh0 = ih0 + P - rr * D;
            const __half* crow = col_base + static_cast<size_t>(rr) * N_tot;
            if (oh0 >= 0 && oh0 + 3 < HO) {
                a0 += __half2float(crow[oh0 + 0]);
                a1 += __half2float(crow[oh0 + 1]);
                a2 += __half2float(crow[oh0 + 2]);
                a3 += __half2float(crow[oh0 + 3]);
            } else {
                if (oh0 + 0 >= 0 && oh0 + 0 < HO) a0 += __half2float(crow[oh0 + 0]);
                if (oh0 + 1 >= 0 && oh0 + 1 < HO) a1 += __half2float(crow[oh0 + 1]);
                if (oh0 + 2 >= 0 && oh0 + 2 < HO) a2 += __half2float(crow[oh0 + 2]);
                if (oh0 + 3 >= 0 && oh0 + 3 < HO) a3 += __half2float(crow[oh0 + 3]);
            }
        }
        uint16_t out[4] = {
            __half_as_ushort(__float2half(a0)),
            __half_as_ushort(__float2half(a1)),
            __half_as_ushort(__float2half(a2)),
            __half_as_ushort(__float2half(a3))
        };
        *reinterpret_cast<uint64_t*>(dx_dst) = *reinterpret_cast<const uint64_t*>(out);
    } else {
        for (int k = 0; k < 4 && ih0 + k < H; ++k) {
            int ih = ih0 + k;
            float acc = 0.0f;
            if (S == 1) {
                for (int rr = 0; rr < R; ++rr) {
                    int oh = ih + P - rr * D;
                    if (oh >= 0 && oh < HO) acc += __half2float(col_base[static_cast<size_t>(rr) * N_tot + oh]);
                }
            } else {
                for (int rr = 0; rr < R; ++rr) {
                    int num = ih + P - rr * D;
                    if (num >= 0) {
                        int oh = num / S;
                        if (oh * S == num && oh < HO) acc += __half2float(col_base[static_cast<size_t>(rr) * N_tot + oh]);
                    }
                }
            }
            dx_dst[k] = __float2half(acc);
        }
    }
}

__launch_bounds__(256)
__global__ void rdna2_batched_col2im_c2d_fast(
    const __half* __restrict__ COL, // [CI * R, B * HO * Q]
    __half* __restrict__ dX,        // [B, CI, H, Q]
    int B, int CI, int H, int Q, int R, int S, int D, int P, int HO,
    uint32_t hq_mult, int hq_sh, uint32_t q_mult, int q_sh
) {
    const int HOQ = HO * Q;
    const int HQ  = H * Q;
    const int M_tot = B * HQ;
    const int m  = blockIdx.x * 256 + threadIdx.x;
    const int ic = blockIdx.y;
    if (m >= M_tot || ic >= CI) return;

    const int b   = fast_div_u32(m, HQ, hq_mult, hq_sh);
    const int rem = m - b * HQ;
    const int ih  = fast_div_u32(rem, Q, q_mult, q_sh);
    const int q   = rem - ih * Q;
    const size_t N_tot = static_cast<size_t>(B) * HOQ;
    const __half* col_base = COL + static_cast<size_t>(ic) * R * N_tot + static_cast<size_t>(b) * HOQ + q;
    float acc = 0.0f;

    if (S == 3 && D == 1) {
        const int num0 = ih + P;
        const int q3 = static_cast<int>(__umulhi(static_cast<uint32_t>(num0), 0xAAAAAAABu) >> 1);
        const int r0 = num0 - q3 * 3;
        int oh = q3;
        for (int rr = r0; rr < R; rr += 3, --oh) {
            if (oh >= 0 && oh < HO) {
                acc += __half2float(col_base[static_cast<size_t>(rr) * N_tot + static_cast<size_t>(oh) * Q]);
            }
        }
    } else if (S == 1) {
        for (int rr = 0; rr < R; ++rr) {
            int oh = ih + P - rr * D;
            if (oh >= 0 && oh < HO) {
                acc += __half2float(col_base[static_cast<size_t>(rr) * N_tot + static_cast<size_t>(oh) * Q]);
            }
        }
    } else {
        for (int rr = 0; rr < R; ++rr) {
            int num = ih + P - rr * D;
            if (num >= 0) {
                int oh = num / S;
                if (oh * S == num && oh < HO) {
                    acc += __half2float(col_base[static_cast<size_t>(rr) * N_tot + static_cast<size_t>(oh) * Q]);
                }
            }
        }
    }
    dX[(static_cast<size_t>(b) * CI + ic) * HQ + rem] = __float2half(acc);
}

template <bool HAS_BIAS>
__launch_bounds__(256)
__global__ void rdna2_transpose_cbn_to_bcn_vec(
    const __half* __restrict__ SRC,  // [C, B, L]
    const __half* __restrict__ BIAS, // [C]
    __half* __restrict__ DST,        // [B, C, L]
    int B, int C, int L,
    uint32_t l_mult, int l_sh
) {
    const int c = blockIdx.y;
    if (c >= C) return;
    const float bv = HAS_BIAS ? __half2float(BIAS[c]) : 0.0f;
    if ((L & 7) == 0 && ((reinterpret_cast<uintptr_t>(SRC) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(DST) & 15) == 0)) {
        const int L8 = L >> 3;
        const int idx = blockIdx.x * 256 + threadIdx.x;
        if (idx >= B * L8) return;
        const int b = fast_div_u32(idx, L8, l_mult, l_sh);
        const int l8 = idx - b * L8;
        int4 v = *reinterpret_cast<const int4*>(SRC + ((static_cast<size_t>(c) * B + b) * L8 + l8) * 8);
        if constexpr (HAS_BIAS) {
            __half* hp = reinterpret_cast<__half*>(&v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) hp[k] = __float2half(__half2float(hp[k]) + bv);
        }
        *reinterpret_cast<int4*>(DST + ((static_cast<size_t>(b) * C + c) * L8 + l8) * 8) = v;
    } else {
        const int idx = blockIdx.x * 256 + threadIdx.x;
        if (idx >= B * L) return;
        const int b = fast_div_u32(idx, L, l_mult, l_sh);
        const int l = idx - b * L;
        __half v = SRC[(static_cast<size_t>(c) * B + b) * L + l];
        if constexpr (HAS_BIAS) v = __float2half(__half2float(v) + bv);
        DST[(static_cast<size_t>(b) * C + c) * L + l] = v;
    }
}

__launch_bounds__(256)
__global__ void rdna2_transpose_bcn_to_cbn_vec(
    const __half* __restrict__ SRC,  // [B, C, L]
    __half* __restrict__ DST,        // [C, B, L]
    int B, int C, int L,
    uint32_t l_mult, int l_sh
) {
    const int c = blockIdx.y;
    if (c >= C) return;
    if ((L & 7) == 0 && ((reinterpret_cast<uintptr_t>(SRC) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(DST) & 15) == 0)) {
        const int L8 = L >> 3;
        const int idx = blockIdx.x * 256 + threadIdx.x;
        if (idx >= B * L8) return;
        const int b = fast_div_u32(idx, L8, l_mult, l_sh);
        const int l8 = idx - b * L8;
        *reinterpret_cast<int4*>(DST + ((static_cast<size_t>(c) * B + b) * L8 + l8) * 8) =
            *reinterpret_cast<const int4*>(SRC + ((static_cast<size_t>(b) * C + c) * L8 + l8) * 8);
    } else {
        const int idx = blockIdx.x * 256 + threadIdx.x;
        if (idx >= B * L) return;
        const int b = fast_div_u32(idx, L, l_mult, l_sh);
        const int l = idx - b * L;
        DST[(static_cast<size_t>(c) * B + b) * L + l] = SRC[(static_cast<size_t>(b) * C + c) * L + l];
    }
}

// Ultra-fast 1-launch bias grad reduction: dB[c] = sum_{n} SRC[c, n] or sum_{b,l} SRC[b, c, l]
__launch_bounds__(256)
__global__ void rdna2_bias_grad_cn_fp16(
    const __half* __restrict__ SRC, // [C, N]
    __half* __restrict__ DB,        // [C]
    int C, int N
) {
    const int c = blockIdx.x;
    if (c >= C) return;
    const int tid = threadIdx.x;
    const __half* row = SRC + static_cast<size_t>(c) * N;
    float sum = 0.0f;
    const bool aln = ((reinterpret_cast<uintptr_t>(row) & 15) == 0);
    int n_vec = aln ? (N & ~7) : 0;
    for (int i = tid * 8; i < n_vec; i += 256 * 8) {
        int4 v = *reinterpret_cast<const int4*>(row + i);
        const __half* hp = reinterpret_cast<const __half*>(&v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) sum += __half2float(hp[k]);
    }
    for (int i = n_vec + tid; i < N; i += 256) sum += __half2float(row[i]);

    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) sum += __shfl_xor(sum, sh, 32);
    __shared__ float ws[8];
    if ((tid & 31) == 0) ws[tid >> 5] = sum;
    __syncthreads();
    if (tid < 8) {
        float tot = ws[tid];
        #pragma unroll
        for (int sh = 4; sh > 0; sh >>= 1) tot += __shfl_xor(tot, sh, 32);
        if (tid == 0) DB[c] = __float2half(tot);
    }
}

__launch_bounds__(256)
__global__ void rdna2_bias_grad_bcl_fp16(
    const __half* __restrict__ SRC, // [B, C, L]
    __half* __restrict__ DB,        // [C]
    int B, int C, int L
) {
    const int c = blockIdx.x;
    if (c >= C) return;
    const int tid = threadIdx.x;
    float sum = 0.0f;
    for (int b = 0; b < B; ++b) {
        const __half* row = SRC + (static_cast<size_t>(b) * C + c) * L;
        const bool aln = ((reinterpret_cast<uintptr_t>(row) & 15) == 0);
        int l_vec = aln ? (L & ~7) : 0;
        for (int i = tid * 8; i < l_vec; i += 256 * 8) {
            int4 v = *reinterpret_cast<const int4*>(row + i);
            const __half* hp = reinterpret_cast<const __half*>(&v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) sum += __half2float(hp[k]);
        }
        for (int i = l_vec + tid; i < L; i += 256) sum += __half2float(row[i]);
    }
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) sum += __shfl_xor(sum, sh, 32);
    __shared__ float ws[8];
    if ((tid & 31) == 0) ws[tid >> 5] = sum;
    __syncthreads();
    if (tid < 8) {
        float tot = ws[tid];
        #pragma unroll
        for (int sh = 4; sh > 0; sh >>= 1) tot += __shfl_xor(tot, sh, 32);
        if (tid == 0) DB[c] = __float2half(tot);
    }
}

// ============================================================================
// 6. Multi-Tensor Exact FP64-Accumulator Fused AdamW (with found_inf 0-bit skip)
// ============================================================================
__launch_bounds__(256)
__global__ void rdna2_exact_adamw_multi(
    float** __restrict__ params,
    const float* const* __restrict__ grads,
    float** __restrict__ exp_avgs,
    float** __restrict__ exp_avg_sqs,
    const int64_t* __restrict__ sizes,
    const int64_t* __restrict__ offsets,
    const float* __restrict__ found_inf,
    int n_tensors,
    int64_t total_elems,
    double lr, double beta1, double beta2, double eps, double wd,
    double bc1, double bc2_sqrt
) {
    if (found_inf != nullptr && *found_inf != 0.0f) return;
    int64_t gidx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (gidx >= total_elems) return;

    int lo = 0, hi = n_tensors - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (offsets[mid] <= gidx) lo = mid;
        else hi = mid - 1;
    }
    int64_t local = gidx - offsets[lo];
    if (local >= sizes[lo]) return;

    const float* gp = grads[lo];
    if (gp == nullptr) return;

    double g = static_cast<double>(gp[local]);
    double p = static_cast<double>(params[lo][local]);
    double m = static_cast<double>(exp_avgs[lo][local]);
    double v = static_cast<double>(exp_avg_sqs[lo][local]);

    p = p * (1.0 - lr * wd);
    m = beta1 * m + (1.0 - beta1) * g;
    v = beta2 * v + (1.0 - beta2) * g * g;
    double denom = (sqrt(v) / bc2_sqrt) + eps;
    p = p - (lr / bc1) * (m / denom);

    params[lo][local] = static_cast<float>(p);
    exp_avgs[lo][local] = static_cast<float>(m);
    exp_avg_sqs[lo][local] = static_cast<float>(v);
}

// Zero-sync GPU step prep: computes (bc1, bc2_sqrt) and increments *step_dev iff *found_inf == 0
__launch_bounds__(32)
__global__ void rdna2_exact_adamw_prep_step(
    const float* __restrict__ found_inf,
    int64_t* __restrict__ step_dev,
    double* __restrict__ bc_buf, // [2]: bc1, bc2_sqrt
    double beta1, double beta2
) {
    if (threadIdx.x != 0) return;
    if (found_inf != nullptr && *found_inf != 0.0f) return;
    int64_t s = (*step_dev) + 1;
    *step_dev = s;
    double sd = static_cast<double>(s);
    bc_buf[0] = 1.0 - pow(beta1, sd);
    bc_buf[1] = sqrt(1.0 - pow(beta2, sd));
}

// Per-tensor zero-sync GPU step prep: increments step_dev[ti] iff *found_inf == 0 && grads[ti] != nullptr
__launch_bounds__(256)
__global__ void rdna2_exact_adamw_prep_pertensor(
    const float* const* __restrict__ grads,
    const float* __restrict__ found_inf,
    int64_t* __restrict__ step_dev, // [n_tensors]
    double* __restrict__ bc_buf,    // [2 * n_tensors]: (bc1, bc2_sqrt) per tensor
    int n_tensors,
    double beta1, double beta2
) {
    if (found_inf != nullptr && *found_inf != 0.0f) return;
    int ti = blockIdx.x * 256 + threadIdx.x;
    if (ti >= n_tensors) return;
    if (grads[ti] == nullptr) return;
    int64_t s = step_dev[ti] + 1;
    step_dev[ti] = s;
    double sd = static_cast<double>(s);
    bc_buf[ti * 2 + 0] = 1.0 - pow(beta1, sd);
    bc_buf[ti * 2 + 1] = sqrt(1.0 - pow(beta2, sd));
}

__launch_bounds__(256)
__global__ void rdna2_exact_adamw_multi_devstep(
    float** __restrict__ params,
    const float* const* __restrict__ grads,
    float** __restrict__ exp_avgs,
    float** __restrict__ exp_avg_sqs,
    const int64_t* __restrict__ sizes,
    const int64_t* __restrict__ offsets,
    const float* __restrict__ found_inf,
    const double* __restrict__ bc_buf,
    int n_tensors,
    int64_t total_elems,
    double lr, double beta1, double beta2, double eps, double wd
) {
    if (found_inf != nullptr && *found_inf != 0.0f) return;
    int64_t gidx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (gidx >= total_elems) return;

    int lo = 0, hi = n_tensors - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (offsets[mid] <= gidx) lo = mid;
        else hi = mid - 1;
    }
    int64_t local = gidx - offsets[lo];
    if (local >= sizes[lo]) return;

    const float* gp = grads[lo];
    if (gp == nullptr) return;

    double bc1 = bc_buf[0];
    double bc2_sqrt = bc_buf[1];
    double g = static_cast<double>(gp[local]);
    double p = static_cast<double>(params[lo][local]);
    double m = static_cast<double>(exp_avgs[lo][local]);
    double v = static_cast<double>(exp_avg_sqs[lo][local]);

    p = p * (1.0 - lr * wd);
    m = beta1 * m + (1.0 - beta1) * g;
    v = beta2 * v + (1.0 - beta2) * g * g;
    double denom = (sqrt(v) / bc2_sqrt) + eps;
    p = p - (lr / bc1) * (m / denom);

    params[lo][local] = static_cast<float>(p);
    exp_avgs[lo][local] = static_cast<float>(m);
    exp_avg_sqs[lo][local] = static_cast<float>(v);
}

// Zero-binary-search float4 vectorized FP64-exact multi-tensor AdamW!
// Each block owns 1 chunk of 1024 floats (256 threads x float4) inside a single tensor.
__launch_bounds__(256)
__global__ void rdna2_exact_adamw_chunked_f4(
    float** __restrict__ params,
    const float* const* __restrict__ grads,
    float** __restrict__ exp_avgs,
    float** __restrict__ exp_avg_sqs,
    const int64_t* __restrict__ sizes,
    const int32_t* __restrict__ chunk_tidx,
    const int64_t* __restrict__ chunk_base,
    const float* __restrict__ found_inf,
    const double* __restrict__ bc_buf,
    int n_chunks,
    double lr, double beta1, double beta2, double eps, double wd
) {
    if (found_inf != nullptr && *found_inf != 0.0f) return;
    int cid = blockIdx.x;
    if (cid >= n_chunks) return;
    int ti = chunk_tidx[cid];
    const float* gp = grads[ti];
    if (gp == nullptr) return;

    float* pp = params[ti];
    float* mp = exp_avgs[ti];
    float* vp = exp_avg_sqs[ti];
    int64_t sz = sizes[ti];
    int64_t idx = chunk_base[cid] + static_cast<int64_t>(threadIdx.x) * 4;
    if (idx >= sz) return;

    const double bc1 = bc_buf[ti * 2 + 0];
    const double bc2_sqrt = bc_buf[ti * 2 + 1];
    const double wd_mul = 1.0 - lr * wd;
    const double one_m_b1 = 1.0 - beta1;
    const double one_m_b2 = 1.0 - beta2;
    const double step_size = lr / bc1;

    auto update_one = [&](float pf_in, float gf_in, float mf_in, float vf_in,
                          float& pf_out, float& mf_out, float& vf_out) {
        double p = static_cast<double>(pf_in) * wd_mul;
        double g = static_cast<double>(gf_in);
        double m = beta1 * static_cast<double>(mf_in) + one_m_b1 * g;
        double v = beta2 * static_cast<double>(vf_in) + one_m_b2 * g * g;
        double denom = (sqrt(v) / bc2_sqrt) + eps;
        p = p - step_size * (m / denom);
        pf_out = static_cast<float>(p);
        mf_out = static_cast<float>(m);
        vf_out = static_cast<float>(v);
    };

    if (idx + 3 < sz &&
        ((reinterpret_cast<uintptr_t>(pp + idx) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(gp + idx) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(mp + idx) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(vp + idx) & 15) == 0)) {
        float4 p4 = *reinterpret_cast<const float4*>(pp + idx);
        float4 g4 = *reinterpret_cast<const float4*>(gp + idx);
        float4 m4 = *reinterpret_cast<const float4*>(mp + idx);
        float4 v4 = *reinterpret_cast<const float4*>(vp + idx);
        float4 po, mo, vo;
        update_one(p4.x, g4.x, m4.x, v4.x, po.x, mo.x, vo.x);
        update_one(p4.y, g4.y, m4.y, v4.y, po.y, mo.y, vo.y);
        update_one(p4.z, g4.z, m4.z, v4.z, po.z, mo.z, vo.z);
        update_one(p4.w, g4.w, m4.w, v4.w, po.w, mo.w, vo.w);
        *reinterpret_cast<float4*>(pp + idx) = po;
        *reinterpret_cast<float4*>(mp + idx) = mo;
        *reinterpret_cast<float4*>(vp + idx) = vo;
    } else {
        for (int u = 0; u < 4 && idx + u < sz; ++u) {
            float po, mo, vo;
            update_one(pp[idx + u], gp[idx + u], mp[idx + u], vp[idx + u], po, mo, vo);
            pp[idx + u] = po;
            mp[idx + u] = mo;
            vp[idx + u] = vo;
        }
    }
}

// Memory-bandwidth-bound FP32 AdamW with FP64-precomputed bias correction scalars
// Verified NRMSE = 4.66e-8 vs FP64 (matches PyTorch native FP32 AdamW, 2.4x faster on RDNA2!)
__launch_bounds__(256)
__global__ void rdna2_fast_adamw_chunked_f4(
    float** __restrict__ params,
    const float* const* __restrict__ grads,
    float** __restrict__ exp_avgs,
    float** __restrict__ exp_avg_sqs,
    const int64_t* __restrict__ sizes,
    const int32_t* __restrict__ chunk_tidx,
    const int64_t* __restrict__ chunk_base,
    const float* __restrict__ found_inf,
    const double* __restrict__ bc_buf,
    int n_chunks,
    double lr, double beta1, double beta2, double eps, double wd
) {
    if (found_inf != nullptr && *found_inf != 0.0f) return;
    int cid = blockIdx.x;
    if (cid >= n_chunks) return;
    int ti = chunk_tidx[cid];
    const float* gp = grads[ti];
    if (gp == nullptr) return;

    float* pp = params[ti];
    float* mp = exp_avgs[ti];
    float* vp = exp_avg_sqs[ti];
    int64_t sz = sizes[ti];
    int64_t idx = chunk_base[cid] + static_cast<int64_t>(threadIdx.x) * 4;
    if (idx >= sz) return;

    // Scalars computed from FP64 bc_buf (uniform across wave, scalar ALU)
    const float wd_mul       = static_cast<float>(1.0 - lr * wd);
    const float b1           = static_cast<float>(beta1);
    const float one_m_b1     = static_cast<float>(1.0 - beta1);
    const float b2           = static_cast<float>(beta2);
    const float one_m_b2     = static_cast<float>(1.0 - beta2);
    const float step_size    = static_cast<float>(lr / bc_buf[ti * 2 + 0]);
    const float inv_bc2_sqrt = static_cast<float>(1.0 / bc_buf[ti * 2 + 1]);
    const float eps_f        = static_cast<float>(eps);

    auto update_one = [&](float p, float g, float m, float v,
                          float& po, float& mo, float& vo) {
        p = p * wd_mul;
        m = b1 * m + one_m_b1 * g;
        v = b2 * v + one_m_b2 * (g * g);
        float denom = sqrtf(v) * inv_bc2_sqrt + eps_f;
        po = p - step_size * (m / denom);
        mo = m;
        vo = v;
    };

    if (idx + 3 < sz &&
        ((reinterpret_cast<uintptr_t>(pp + idx) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(gp + idx) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(mp + idx) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(vp + idx) & 15) == 0)) {
        float4 p4 = *reinterpret_cast<const float4*>(pp + idx);
        float4 g4 = *reinterpret_cast<const float4*>(gp + idx);
        float4 m4 = *reinterpret_cast<const float4*>(mp + idx);
        float4 v4 = *reinterpret_cast<const float4*>(vp + idx);
        float4 po, mo, vo;
        update_one(p4.x, g4.x, m4.x, v4.x, po.x, mo.x, vo.x);
        update_one(p4.y, g4.y, m4.y, v4.y, po.y, mo.y, vo.y);
        update_one(p4.z, g4.z, m4.z, v4.z, po.z, mo.z, vo.z);
        update_one(p4.w, g4.w, m4.w, v4.w, po.w, mo.w, vo.w);
        *reinterpret_cast<float4*>(pp + idx) = po;
        *reinterpret_cast<float4*>(mp + idx) = mo;
        *reinterpret_cast<float4*>(vp + idx) = vo;
    } else {
        for (int u = 0; u < 4 && idx + u < sz; ++u) {
            float po, mo, vo;
            update_one(pp[idx + u], gp[idx + u], mp[idx + u], vp[idx + u], po, mo, vo);
            pp[idx + u] = po;
            mp[idx + u] = mo;
            vp[idx + u] = vo;
        }
    }
}

#include "v7_dw_multir.hip"

extern "C" {

int rdna2_conv1d_fwd_launch(
    const __half* X, const __half* W, const __half* BIAS, __half* Y,
    int B, int CI, int CO, int TI, int TO, int R, int S, int D, int P, int G,
    int has_bias, hipStream_t stream
) {
    if (B <= 0 || CI <= 0 || CO <= 0 || TI <= 0 || TO <= 0 || R <= 0 || D <= 0 || P < 0) return -1;
    if (S != 1 || G != 1 || TO != TI) return -2;
    if (TO != TI + 2 * P - D * (R - 1)) return -2;
    if (has_bias && BIAS == nullptr) return -1;
    if (CI >= 192 && CO >= 192 && (CI * CO >= 65536)) {
        int N_tot = B * TI;
        dim3 grid((CO + 127) / 128, (N_tot + 127) / 128);
        if (!grid_ok(grid)) return -3;
        if (has_bias) hipLaunchKernelGGL((rdna2_conv2d_kx1_fwd_128x128x16<true>), grid, dim3(256), 0, stream, X, W, BIAS, Y, B, CI, CO, TI, 1, R, 1, D, P, TI);
        else          hipLaunchKernelGGL((rdna2_conv2d_kx1_fwd_128x128x16<false>), grid, dim3(256), 0, stream, X, W, BIAS, Y, B, CI, CO, TI, 1, R, 1, D, P, TI);
        return static_cast<int>(hipGetLastError());
    }
    if (CO <= 32) {
        dim3 grid((CO + 31) / 32, (TI + 127) / 128, B);
        if (!grid_ok(grid)) return -3;
        if (has_bias) hipLaunchKernelGGL((rdna2_conv1d_fwd_dx_kernel<32, false, true>), grid, dim3(128), 0, stream, X, W, BIAS, Y, B, CI, CO, TI, R, D, P);
        else          hipLaunchKernelGGL((rdna2_conv1d_fwd_dx_kernel<32, false, false>), grid, dim3(128), 0, stream, X, W, BIAS, Y, B, CI, CO, TI, R, D, P);
    } else {
        dim3 grid((CO + 63) / 64, (TI + 127) / 128, B);
        if (!grid_ok(grid)) return -3;
        if (has_bias) hipLaunchKernelGGL((rdna2_conv1d_fwd_dx_kernel<64, false, true>), grid, dim3(256), 0, stream, X, W, BIAS, Y, B, CI, CO, TI, R, D, P);
        else          hipLaunchKernelGGL((rdna2_conv1d_fwd_dx_kernel<64, false, false>), grid, dim3(256), 0, stream, X, W, BIAS, Y, B, CI, CO, TI, R, D, P);
    }
    return static_cast<int>(hipGetLastError());
}

int rdna2_conv1d_dx_launch(
    const __half* dY, const __half* W, __half* dX,
    int B, int CI, int CO, int TI, int TO, int R, int S, int D, int P, int G,
    hipStream_t stream
) {
    if (B <= 0 || CI <= 0 || CO <= 0 || TI <= 0 || TO <= 0 || R <= 0 || D <= 0 || P < 0) return -1;
    if (S != 1 || G != 1 || TO != TI) return -2;
    if (TO != TI + 2 * P - D * (R - 1)) return -2;
    if (CI >= 192 && CO >= 192 && D == 1 && (CI * CO >= 65536)) {
        int N_tot = B * TI;
        dim3 grid((CI + 127) / 128, (N_tot + 127) / 128, 1);
        if (!grid_ok(grid)) return -3;
        hipLaunchKernelGGL(rdna2_conv2d_kx1_dx_128x128x16, grid, dim3(256), 0, stream, dY, W, dX, B, CI, CO, TI, 1, R, 1, P, TI);
        return static_cast<int>(hipGetLastError());
    }
    if (CI <= 32) {
        dim3 grid((CI + 31) / 32, (TI + 127) / 128, B);
        if (!grid_ok(grid)) return -3;
        hipLaunchKernelGGL((rdna2_conv1d_fwd_dx_kernel<32, true, false>), grid, dim3(128), 0, stream, dY, W, nullptr, dX, B, CI, CO, TI, R, D, P);
    } else {
        dim3 grid((CI + 63) / 64, (TI + 127) / 128, B);
        if (!grid_ok(grid)) return -3;
        hipLaunchKernelGGL((rdna2_conv1d_fwd_dx_kernel<64, true, false>), grid, dim3(256), 0, stream, dY, W, nullptr, dX, B, CI, CO, TI, R, D, P);
    }
    return static_cast<int>(hipGetLastError());
}

int rdna2_conv1d_dw_launch(
    const __half* X, const __half* dY, float* PART, __half* DW,
    int B, int CI, int CO, int TI, int TO, int R, int S, int D, int P, int G, int split_t,
    hipStream_t stream
) {
    if (B <= 0 || CI <= 0 || CO <= 0 || TI <= 0 || TO <= 0 || R <= 0 || S <= 0 || D <= 0 || P < 0 || split_t <= 0) return -1;
    if (G != 1) return -2;
    int expected_to = (TI + 2 * P - D * (R - 1) - 1) / S + 1;
    if (TO != expected_to) return -2;
    int total_splits = B * split_t;
    int total_w = CO * CI * R;
    if (CI * CO <= 128 && (CI == 1 || CO == 1 || S > 1)) {
        dim3 grid(CO * CI, R, total_splits);
        if (!grid_ok(grid)) return -3;
        hipLaunchKernelGGL(rdna2_conv1d_dw_smallc_stride_partial, grid, dim3(256), 0, stream,
            X, dY, PART, B, CI, CO, TI, TO, R, S, D, P, split_t);
    } else if (S != 1 || TO != TI) {
        return -2;
    } else if (CI <= 32 && CO <= 32) {
        int gx = ((CO + 31) / 32) * ((CI + 31) / 32);
        dim3 grid(gx, R, total_splits);
        if (!grid_ok(grid)) return -3;
        hipLaunchKernelGGL(rdna2_conv1d_dw_32x32x32_partial, grid, dim3(64), 0, stream,
            X, dY, PART, B, CI, CO, TI, R, D, P, split_t);
    } else if (CI >= 128 && CO >= 128) {
        int gx = ((CO + 127) / 128) * ((CI + 127) / 128);
        if (B == 1 && split_t == 1) {
            dim3 grid(gx, R, 1);
            if (!grid_ok(grid)) return -3;
            hipLaunchKernelGGL((rdna2_conv1d_dw_128x128x32_partial<true>), grid, dim3(256), 0, stream,
                X, dY, nullptr, DW, B, CI, CO, TI, R, D, P, 1);
            return static_cast<int>(hipGetLastError());
        }
        dim3 grid(gx, R, total_splits);
        if (!grid_ok(grid)) return -3;
        hipLaunchKernelGGL((rdna2_conv1d_dw_128x128x32_partial<false>), grid, dim3(256), 0, stream,
            X, dY, PART, DW, B, CI, CO, TI, R, D, P, split_t);
    } else {
        int gx = ((CO + 63) / 64) * ((CI + 63) / 64);
        dim3 grid(gx, R, total_splits);
        if (!grid_ok(grid)) return -3;
        hipLaunchKernelGGL(rdna2_conv1d_dw_64x64x64_partial, grid, dim3(256), 0, stream,
            X, dY, PART, B, CI, CO, TI, R, D, P, split_t);
    }
    hipLaunchKernelGGL(rdna2_dw_reduce_fp16, dim3((total_w + 255) / 256), dim3(256), 0, stream, PART, DW, total_w, total_splits);
    return static_cast<int>(hipGetLastError());
}

int rdna2_conv2d_kx1_fwd_launch(
    const __half* X, const __half* W, const __half* BIAS, __half* Y,
    int B, int CI, int CO, int H, int Q, int R, int S, int D, int P, int HO,
    int has_bias, hipStream_t stream
) {
    if (B <= 0 || CI <= 0 || CO <= 0 || H <= 0 || Q <= 0 || R <= 0 || S <= 0 || D <= 0 || P < 0 || HO <= 0) return -1;
    int expected_ho = (H + 2 * P - D * (R - 1) - 1) / S + 1;
    if (HO != expected_ho) return -2;
    if (has_bias && BIAS == nullptr) return -1;
    int N_tot = B * HO * Q;
    if (CO == 1) {
        int grid = (N_tot + 7) / 8; // 8 warps per block
        if (has_bias) hipLaunchKernelGGL((rdna2_conv2d_kx1_fwd_co1<true>), dim3(grid), dim3(256), 0, stream, X, W, BIAS, Y, B, CI, H, Q, R, S, D, P, HO);
        else          hipLaunchKernelGGL((rdna2_conv2d_kx1_fwd_co1<false>), dim3(grid), dim3(256), 0, stream, X, W, BIAS, Y, B, CI, H, Q, R, S, D, P, HO);
        return static_cast<int>(hipGetLastError());
    }
    if (CO >= 128 && CI >= 128 && (CI * CO >= 65536)) {
        int blocks_128 = ((CO + 127) / 128) * ((N_tot + 127) / 128);
        if (blocks_128 < 160) {
            dim3 grid((CO + 127) / 128, (N_tot + 63) / 64);
            if (!grid_ok(grid)) return -3;
            if (has_bias) hipLaunchKernelGGL((rdna2_conv2d_kx1_fwd_128x64x32<true>), grid, dim3(256), 0, stream, X, W, BIAS, Y, B, CI, CO, H, Q, R, S, D, P, HO);
            else          hipLaunchKernelGGL((rdna2_conv2d_kx1_fwd_128x64x32<false>), grid, dim3(256), 0, stream, X, W, BIAS, Y, B, CI, CO, H, Q, R, S, D, P, HO);
            return static_cast<int>(hipGetLastError());
        }
        dim3 grid((CO + 127) / 128, (N_tot + 127) / 128);
        if (!grid_ok(grid)) return -3;
        if (has_bias) hipLaunchKernelGGL((rdna2_conv2d_kx1_fwd_128x128x16<true>), grid, dim3(256), 0, stream, X, W, BIAS, Y, B, CI, CO, H, Q, R, S, D, P, HO);
        else          hipLaunchKernelGGL((rdna2_conv2d_kx1_fwd_128x128x16<false>), grid, dim3(256), 0, stream, X, W, BIAS, Y, B, CI, CO, H, Q, R, S, D, P, HO);
        return static_cast<int>(hipGetLastError());
    }
    dim3 grid((CO + 63) / 64, (N_tot + 127) / 128);
    if (!grid_ok(grid)) return -3;
    if (has_bias) hipLaunchKernelGGL((rdna2_conv2d_kx1_fwd_64x128x32<true>), grid, dim3(256), 0, stream, X, W, BIAS, Y, B, CI, CO, H, Q, R, S, D, P, HO);
    else          hipLaunchKernelGGL((rdna2_conv2d_kx1_fwd_64x128x32<false>), grid, dim3(256), 0, stream, X, W, BIAS, Y, B, CI, CO, H, Q, R, S, D, P, HO);
    return static_cast<int>(hipGetLastError());
}

int rdna2_conv2d_kx1_dx_launch(
    const __half* dY, const __half* W, __half* dX,
    int B, int CI, int CO, int H, int Q, int R, int S, int P, int HO,
    hipStream_t stream
) {
    if (B <= 0 || CI <= 0 || CO <= 0 || H <= 0 || Q <= 0 || R <= 0 || S <= 0 || P < 0 || HO <= 0) return -1;
    int expected_ho = (H + 2 * P - R) / S + 1;
    if (HO != expected_ho) return -2;
    int max_hp = (H - 1) / S + 1;
    int max_n_phase = B * max_hp * Q;
    if (CI >= 128 && CO >= 128 && (CI * CO >= 65536)) {
        dim3 grid((CI + 127) / 128, (max_n_phase + 127) / 128, S);
        if (!grid_ok(grid)) return -3;
        hipLaunchKernelGGL(rdna2_conv2d_kx1_dx_128x128x16, grid, dim3(256), 0, stream, dY, W, dX, B, CI, CO, H, Q, R, S, P, HO);
        return static_cast<int>(hipGetLastError());
    }
    dim3 grid((CI + 63) / 64, (max_n_phase + 127) / 128, S);
    if (!grid_ok(grid)) return -3;
    hipLaunchKernelGGL(rdna2_conv2d_kx1_dx_64x128x32, grid, dim3(256), 0, stream, dY, W, dX, B, CI, CO, H, Q, R, S, P, HO);
    return static_cast<int>(hipGetLastError());
}

int rdna2_conv2d_kx1_dw_launch(
    const __half* X, const __half* dY, float* PART, __half* DW,
    int B, int CI, int CO, int H, int Q, int R, int S, int P, int HO, int split_n,
    hipStream_t stream
) {
    if (B <= 0 || CI <= 0 || CO <= 0 || H <= 0 || Q <= 0 || R <= 0 || S <= 0 || P < 0 || HO <= 0 || split_n <= 0) return -1;
    int expected_ho = (H + 2 * P - R) / S + 1;
    if (HO != expected_ho) return -2;
    int total_w = CO * CI * R;
    if (CI >= 128 && CO >= 128) {
        uint32_t hoq_mult, q_mult;
        int hoq_sh, q_sh;
        compute_fast_div(HO * Q, hoq_mult, hoq_sh);
        compute_fast_div(Q, q_mult, q_sh);
        int gx = ((CO + 127) / 128) * ((CI + 127) / 128);
        if (split_n == 1 || gx * R >= 160) {
            dim3 grid(gx, R, 1);
            if (!grid_ok(grid)) return -3;
            hipLaunchKernelGGL((rdna2_conv2d_kx1_dw_128x128x16_partial<true>), grid, dim3(256), 0, stream,
                X, dY, nullptr, DW, B, CI, CO, H, Q, R, S, P, HO, 1, hoq_mult, hoq_sh, q_mult, q_sh);
            return static_cast<int>(hipGetLastError());
        }
        dim3 grid(gx, R, split_n);
        if (!grid_ok(grid)) return -3;
        hipLaunchKernelGGL((rdna2_conv2d_kx1_dw_128x128x16_partial<false>), grid, dim3(256), 0, stream,
            X, dY, PART, DW, B, CI, CO, H, Q, R, S, P, HO, split_n, hoq_mult, hoq_sh, q_mult, q_sh);
    } else {
        int gx = ((CO + 63) / 64) * ((CI + 63) / 64);
        dim3 grid(gx, R, split_n);
        if (!grid_ok(grid)) return -3;
        hipLaunchKernelGGL(rdna2_conv2d_kx1_dw_64x64x32_partial, grid, dim3(256), 0, stream, X, dY, PART, B, CI, CO, H, Q, R, S, P, HO, split_n);
    }
    hipLaunchKernelGGL(rdna2_dw_reduce_fp16, dim3((total_w + 255) / 256), dim3(256), 0, stream, PART, DW, total_w, split_n);
    return static_cast<int>(hipGetLastError());
}

int rdna2_gconv1d_ci4_fwd_launch(
    const __half* X, const __half* W, const __half* BIAS, __half* Y,
    int B, int CI, int CO, int TI, int TO, int K, int S, int P, int G, int has_bias,
    hipStream_t stream
) {
    if (B <= 0 || CI <= 0 || CO <= 0 || TI <= 0 || TO <= 0 || K <= 0 || S <= 0 || P < 0 || G <= 0) return -1;
    if (CI % G != 0 || CO % G != 0 || (CI / G) > 4 || (CO / G) > 16 || K > 48 || S > 4) return -2;
    if (TO != (TI + 2 * P - K) / S + 1) return -2;
    if (has_bias && BIAS == nullptr) return -1;
    dim3 grid((TO + 63) / 64, G, B);
    if (!grid_ok(grid)) return -3;
    if (has_bias) hipLaunchKernelGGL((rdna2_gconv1d_ci4_fwd<true>), grid, dim3(256), 0, stream, X, W, BIAS, Y, B, CI, CO, TI, TO, K, S, P, G);
    else          hipLaunchKernelGGL((rdna2_gconv1d_ci4_fwd<false>), grid, dim3(256), 0, stream, X, W, BIAS, Y, B, CI, CO, TI, TO, K, S, P, G);
    return static_cast<int>(hipGetLastError());
}

int rdna2_gconv1d_ci4_dx_launch(
    const __half* dY, const __half* W, __half* dX,
    int B, int CI, int CO, int TI, int TO, int K, int S, int P, int G,
    hipStream_t stream
) {
    if (B <= 0 || CI <= 0 || CO <= 0 || TI <= 0 || TO <= 0 || K <= 0 || S <= 0 || P < 0 || G <= 0) return -1;
    if (CI % G != 0 || CO % G != 0 || (CI / G) > 4 || (CO / G) > 16 || K > 48 || S > 4) return -2;
    if ((62 + K) / S + 2 > 40) return -2; // guard dYs[16][40] LDS capacity
    if (TO != (TI + 2 * P - K) / S + 1) return -2;
    dim3 grid((TI + 63) / 64, G, B);
    if (!grid_ok(grid)) return -3;
    hipLaunchKernelGGL(rdna2_gconv1d_ci4_dx, grid, dim3(256), 0, stream, dY, W, dX, B, CI, CO, TI, TO, K, S, P, G);
    return static_cast<int>(hipGetLastError());
}

int rdna2_gconv1d_ci4_dw_launch(
    const __half* X, const __half* dY, float* PART, __half* DW,
    int B, int CI, int CO, int TI, int TO, int K, int S, int P, int G, int split_t,
    hipStream_t stream
) {
    if (B <= 0 || CI <= 0 || CO <= 0 || TI <= 0 || TO <= 0 || K <= 0 || S <= 0 || P < 0 || G <= 0 || split_t <= 0) return -1;
    if (CI % G != 0 || CO % G != 0 || (CI / G) > 4 || (CO / G) > 16) return -2;
    if (TO != (TI + 2 * P - K) / S + 1) return -2;
    int total_splits = B * split_t;
    int total_w = CO * (CI / G) * K;
    dim3 grid(G, K, total_splits);
    if (!grid_ok(grid)) return -3;
    hipLaunchKernelGGL(rdna2_gconv1d_ci4_dw_partial, grid, dim3(256), 0, stream, X, dY, PART, B, CI, CO, TI, TO, K, S, P, G, split_t);
    hipLaunchKernelGGL(rdna2_dw_reduce_fp16, dim3((total_w + 255) / 256), dim3(256), 0, stream, PART, DW, total_w, total_splits);
    return static_cast<int>(hipGetLastError());
}

int rdna2_exact_adamw_launch(
    float** params, const float* const* grads, float** exp_avgs, float** exp_avg_sqs,
    const int64_t* sizes, const int64_t* offsets, const float* found_inf,
    int n_tensors, int64_t total_elems,
    double lr, double beta1, double beta2, double eps, double wd, int step,
    hipStream_t stream
) {
    if (n_tensors <= 0 || total_elems <= 0 || step <= 0) return -1;
    double bc1 = 1.0 - pow(beta1, static_cast<double>(step));
    double bc2_sqrt = sqrt(1.0 - pow(beta2, static_cast<double>(step)));
    if (bc1 <= 0.0 || bc2_sqrt <= 0.0) return -1;
    int grid = static_cast<int>((total_elems + 255) / 256);
    hipLaunchKernelGGL(rdna2_exact_adamw_multi, dim3(grid), dim3(256), 0, stream,
        params, grads, exp_avgs, exp_avg_sqs, sizes, offsets, found_inf, n_tensors, total_elems,
        lr, beta1, beta2, eps, wd, bc1, bc2_sqrt);
    return static_cast<int>(hipGetLastError());
}

int rdna2_exact_adamw_devstep_launch(
    float** params, const float* const* grads, float** exp_avgs, float** exp_avg_sqs,
    const int64_t* sizes, const int64_t* offsets, const float* found_inf,
    int64_t* step_dev, double* bc_buf,
    int n_tensors, int64_t total_elems,
    double lr, double beta1, double beta2, double eps, double wd,
    hipStream_t stream
) {
    if (n_tensors <= 0 || total_elems <= 0 || step_dev == nullptr || bc_buf == nullptr) return -1;
    hipLaunchKernelGGL(rdna2_exact_adamw_prep_step, dim3(1), dim3(32), 0, stream,
        found_inf, step_dev, bc_buf, beta1, beta2);
    int grid = static_cast<int>((total_elems + 255) / 256);
    hipLaunchKernelGGL(rdna2_exact_adamw_multi_devstep, dim3(grid), dim3(256), 0, stream,
        params, grads, exp_avgs, exp_avg_sqs, sizes, offsets, found_inf, bc_buf,
        n_tensors, total_elems, lr, beta1, beta2, eps, wd);
    return static_cast<int>(hipGetLastError());
}

int rdna2_exact_adamw_chunked_launch(
    float** params, const float* const* grads, float** exp_avgs, float** exp_avg_sqs,
    const int64_t* sizes, const int32_t* chunk_tidx, const int64_t* chunk_base,
    const float* found_inf, int64_t* step_dev, double* bc_buf,
    int n_tensors, int n_chunks,
    double lr, double beta1, double beta2, double eps, double wd,
    hipStream_t stream
) {
    if (n_tensors <= 0 || n_chunks <= 0 || step_dev == nullptr || bc_buf == nullptr) return -1;
    hipLaunchKernelGGL(rdna2_exact_adamw_prep_pertensor, dim3((n_tensors + 255) / 256), dim3(256), 0, stream,
        grads, found_inf, step_dev, bc_buf, n_tensors, beta1, beta2);
    hipLaunchKernelGGL(rdna2_exact_adamw_chunked_f4, dim3(n_chunks), dim3(256), 0, stream,
        params, grads, exp_avgs, exp_avg_sqs, sizes, chunk_tidx, chunk_base, found_inf, bc_buf,
        n_chunks, lr, beta1, beta2, eps, wd);
    return static_cast<int>(hipGetLastError());
}

int rdna2_fast_adamw_chunked_launch(
    float** params, const float* const* grads, float** exp_avgs, float** exp_avg_sqs,
    const int64_t* sizes, const int32_t* chunk_tidx, const int64_t* chunk_base,
    const float* found_inf, int64_t* step_dev, double* bc_buf,
    int n_tensors, int n_chunks,
    double lr, double beta1, double beta2, double eps, double wd,
    hipStream_t stream
) {
    if (n_tensors <= 0 || n_chunks <= 0 || step_dev == nullptr || bc_buf == nullptr) return -1;
    hipLaunchKernelGGL(rdna2_exact_adamw_prep_pertensor, dim3((n_tensors + 255) / 256), dim3(256), 0, stream,
        grads, found_inf, step_dev, bc_buf, n_tensors, beta1, beta2);
    hipLaunchKernelGGL(rdna2_fast_adamw_chunked_f4, dim3(n_chunks), dim3(256), 0, stream,
        params, grads, exp_avgs, exp_avg_sqs, sizes, chunk_tidx, chunk_base, found_inf, bc_buf,
        n_chunks, lr, beta1, beta2, eps, wd);
    return static_cast<int>(hipGetLastError());
}

int rdna2_batched_im2col_launch(
    const __half* X, __half* COL,
    int B, int CI, int H, int Q, int R, int S, int D, int P, int HO,
    hipStream_t stream
) {
    if (B <= 0 || CI <= 0 || H <= 0 || Q <= 0 || R <= 0 || S <= 0 || D <= 0 || P < 0 || HO <= 0) return -1;
    if (Q == 1) {
        dim3 grid((HO + 2047) / 2048, CI, B);
        if (!grid_ok(grid)) return -3;
        hipLaunchKernelGGL(rdna2_batched_im2col_c1d_vec8, grid, dim3(256), 0, stream,
            X, COL, B, CI, H, R, S, D, P, HO);
    } else {
        uint32_t hoq_mult, q_mult; int hoq_sh, q_sh;
        int HOQ = HO * Q;
        compute_fast_div(HOQ, hoq_mult, hoq_sh);
        compute_fast_div(Q, q_mult, q_sh);
        int N_tot = B * HOQ;
        dim3 grid((N_tot + 255) / 256, CI);
        if (!grid_ok(grid)) return -3;
        hipLaunchKernelGGL(rdna2_batched_im2col_c2d_fast, grid, dim3(256), 0, stream,
            X, COL, B, CI, H, Q, R, S, D, P, HO, hoq_mult, hoq_sh, q_mult, q_sh);
    }
    return static_cast<int>(hipGetLastError());
}

int rdna2_batched_col2im_launch(
    const __half* COL, __half* dX,
    int B, int CI, int H, int Q, int R, int S, int D, int P, int HO,
    hipStream_t stream
) {
    if (B <= 0 || CI <= 0 || H <= 0 || Q <= 0 || R <= 0 || S <= 0 || D <= 0 || P < 0 || HO <= 0) return -1;
    if (Q == 1) {
        dim3 grid((H + 1023) / 1024, CI, B);
        if (!grid_ok(grid)) return -3;
        hipLaunchKernelGGL(rdna2_batched_col2im_c1d_vec4, grid, dim3(256), 0, stream,
            COL, dX, B, CI, H, R, S, D, P, HO);
    } else {
        uint32_t hq_mult, q_mult; int hq_sh, q_sh;
        int HQ = H * Q;
        compute_fast_div(HQ, hq_mult, hq_sh);
        compute_fast_div(Q, q_mult, q_sh);
        int M_tot = B * HQ;
        dim3 grid((M_tot + 255) / 256, CI);
        if (!grid_ok(grid)) return -3;
        hipLaunchKernelGGL(rdna2_batched_col2im_c2d_fast, grid, dim3(256), 0, stream,
            COL, dX, B, CI, H, Q, R, S, D, P, HO, hq_mult, hq_sh, q_mult, q_sh);
    }
    return static_cast<int>(hipGetLastError());
}

int rdna2_transpose_cbn_to_bcn_launch(
    const __half* SRC, const __half* BIAS, __half* DST,
    int B, int C, int L, int has_bias, hipStream_t stream
) {
    if (B <= 0 || C <= 0 || L <= 0) return -1;
    if (has_bias && BIAS == nullptr) return -1;
    bool vec8 = ((L & 7) == 0) && ((reinterpret_cast<uintptr_t>(SRC) & 15) == 0) &&
                ((reinterpret_cast<uintptr_t>(DST) & 15) == 0);
    int Leff = vec8 ? (L >> 3) : L;
    uint32_t l_mult; int l_sh;
    compute_fast_div(Leff, l_mult, l_sh);
    dim3 grid((B * Leff + 255) / 256, C);
    if (!grid_ok(grid)) return -3;
    if (has_bias) hipLaunchKernelGGL((rdna2_transpose_cbn_to_bcn_vec<true>), grid, dim3(256), 0, stream, SRC, BIAS, DST, B, C, L, l_mult, l_sh);
    else          hipLaunchKernelGGL((rdna2_transpose_cbn_to_bcn_vec<false>), grid, dim3(256), 0, stream, SRC, BIAS, DST, B, C, L, l_mult, l_sh);
    return static_cast<int>(hipGetLastError());
}

int rdna2_transpose_bcn_to_cbn_launch(
    const __half* SRC, __half* DST,
    int B, int C, int L, hipStream_t stream
) {
    if (B <= 0 || C <= 0 || L <= 0) return -1;
    bool vec8 = ((L & 7) == 0) && ((reinterpret_cast<uintptr_t>(SRC) & 15) == 0) &&
                ((reinterpret_cast<uintptr_t>(DST) & 15) == 0);
    int Leff = vec8 ? (L >> 3) : L;
    uint32_t l_mult; int l_sh;
    compute_fast_div(Leff, l_mult, l_sh);
    dim3 grid((B * Leff + 255) / 256, C);
    if (!grid_ok(grid)) return -3;
    hipLaunchKernelGGL(rdna2_transpose_bcn_to_cbn_vec, grid, dim3(256), 0, stream, SRC, DST, B, C, L, l_mult, l_sh);
    return static_cast<int>(hipGetLastError());
}

int rdna2_bias_grad_cn_launch(
    const __half* SRC, __half* DB,
    int C, int N, hipStream_t stream
) {
    if (C <= 0 || N <= 0) return -1;
    hipLaunchKernelGGL(rdna2_bias_grad_cn_fp16, dim3(C), dim3(256), 0, stream, SRC, DB, C, N);
    return static_cast<int>(hipGetLastError());
}

int rdna2_bias_grad_bcl_launch(
    const __half* SRC, __half* DB,
    int B, int C, int L, hipStream_t stream
) {
    if (B <= 0 || C <= 0 || L <= 0) return -1;
    hipLaunchKernelGGL(rdna2_bias_grad_bcl_fp16, dim3(C), dim3(256), 0, stream, SRC, DB, B, C, L);
    return static_cast<int>(hipGetLastError());
}

} // extern "C"

#include "v7_implicit.hip"
#include "v7_implicit_packedx.hip"
#include "rdna2_cast_fusion.hip"
#include "v7_gemm_layout.hip"
#include "v7_gemm_padded.hip"
#include "v7_winograd.hip"
#include "v8_exact_kernels.hip"
#include "v8_polyphase_s3.hip"
#include "v9_polyphase.hip"
#include "v9_coset_winograd.hip"
#include "v9_weightnorm.hip"
#include "v9_dw_lds.hip"
#include "v10_resblock.hip"
