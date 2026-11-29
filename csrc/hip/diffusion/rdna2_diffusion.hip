// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>
#include <type_traits>

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16);
}

// ============================================================================
// Production RDNA2 (gfx1030) Direct HIP Diffusion Kernel Library (Phase-2)
// 1. rdna2_sdot4_128x128_prod: Wave32 v_dot4c_i32_i8, 0 VGPR spills,
//    loop-invariant store_col + quarter-grouped XOR LDS swizzle (32 KiB -> 4 WGs/WGP),
//    100% bit-exact int32 accumulation + exact IEEE epilogue.
// 2. rdna2_sdot4_128x128x64_splitk_prod: Upgraded 32 KiB XOR LDS + quarter-unroll4
//    exact int32 Split-K for small-grid deep-K shapes.
// 3. rdna2_fused_convrot256_quant_k4096 / _prod: Intra-Wave32 butterfly shuffle
//    for Hadamard stages 1-3 + register-resident fast path for K<=4096 (4.2 KiB LDS,
//    up to 4 WGs/CU) + unlocked occupancy & 3.6x fewer barriers for K<=12288 (0 ULP).
// ============================================================================

#define LDS_PAD 4

__device__ __forceinline__ int32_t sdot4_i8(int32_t a, int32_t b, int32_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    return c;
#endif
}

#pragma clang fp contract(off)
__device__ __forceinline__ float apply_epi_nofma(
    int32_t acc, float sa, float sb, float bias_val, float rv, float rs,
    bool has_bias, bool has_residual
) {
    float scale = sa * sb;
    float val = static_cast<float>(acc) * scale;
    if (has_bias) val = val + bias_val;
    if (has_residual) val = rv + (val * rs);
    return val;
}
#pragma clang fp contract(fast)

template <bool SCALAR_B, bool HAS_BIAS, bool HAS_RESIDUAL, bool SEPARATE_FMA>
__device__ __forceinline__ float apply_epi(
    int32_t acc, float sa, float sb, float bias_val, float rv, float rs
) {
    if constexpr (SEPARATE_FMA) {
        return apply_epi_nofma(acc, sa, sb, bias_val, rv, rs, HAS_BIAS, HAS_RESIDUAL);
    } else {
        float scale = sa * sb;
        float val = static_cast<float>(acc) * scale;
        if constexpr (HAS_BIAS) val = val + bias_val;
        if constexpr (HAS_RESIDUAL) val = fmaf(val, rs, rv);
        return val;
    }
}

__device__ __forceinline__ void mma_8x8_sdot4(
    int32_t acc[8][8], const int32_t a[8], const int32_t b[8]
) {
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[i][j] = sdot4_i8(a[i], b[j], acc[i][j]);
}

// ----------------------------------------------------------------------------
// 1. 128x128x64 (fast path K%64==0) & 128x128x32 (K%32==0)
//    OUT_DTYPE: 0=fp32, 1=fp16, 2=bf16
// ----------------------------------------------------------------------------
template <bool SCALAR_B, bool HAS_BIAS, bool HAS_RESIDUAL, bool SEPARATE_FMA,
          int BK, int OUT_DTYPE, int KK_UNROLL = 1, bool LDS_SWIZZLE = false>
__attribute__((amdgpu_waves_per_eu(6, 8)))
__launch_bounds__(256)
__global__ void rdna2_sdot4_128x128_prod(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    void* __restrict__ C_void,
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b,
    const float* __restrict__ bias,
    const float* __restrict__ residual,
    const float* __restrict__ residual_scale,
    int M, int N, int K
) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK4 = BK / 4;
    constexpr int K_CHUNKS = BK / 16;
    constexpr int STRIDE_A = BM + (LDS_SWIZZLE ? 0 : LDS_PAD);
    constexpr int STRIDE_B = BN + (LDS_SWIZZLE ? 0 : LDS_PAD);
    // XOR only permutes each LDS K row; the original row/value pairing and
    // increasing-K int32 accumulation order remain unchanged.
    auto lds_column = [](int row, int kk) {
        if constexpr (LDS_SWIZZLE) return row ^ ((kk >> 2) * (32 / K_CHUNKS));
        return row;
    };
    constexpr int GROUP_M = 8;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int pid = blockIdx.x;
    const int num_in_group = GROUP_M * num_n;
    const int group_id = pid / num_in_group;
    const int first_m = group_id * GROUP_M;
    const int group_size_m = min(num_m - first_m, GROUP_M);
    const int in_group = pid % num_in_group;
    const int bm = first_m + (in_group % group_size_m);
    const int bn = in_group / group_size_m;

    const int block_m = bm * BM;
    const int block_n = bn * BN;

    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;

    const int K16 = K >> 4;
    const int4* A4 = reinterpret_cast<const int4*>(A);
    const int4* B4 = reinterpret_cast<const int4*>(B);

    __shared__ int32_t As[2][BK4][STRIDE_A];
    __shared__ int32_t Bs[2][BK4][STRIDE_B];

    int32_t acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[i][j] = 0;

    constexpr int LOADS_PER_THR = (BM * K_CHUNKS) / 256;
    const int load_row_base = tid / K_CHUNKS;
    const int load_kc = tid % K_CHUNKS;
    const int load_k4 = load_kc * 4;
    constexpr int ROW_STRIDE_LOAD = 256 / K_CHUNKS;

    int4 pa[LOADS_PER_THR], pb[LOADS_PER_THR];

    auto load_gmem = [&](int ks) {
        int k16 = ks * K_CHUNKS + load_kc;
        #pragma unroll
        for (int l = 0; l < LOADS_PER_THR; ++l) {
            int r = load_row_base + l * ROW_STRIDE_LOAD;
            int ga = block_m + r;
            int gb = block_n + r;
            pa[l] = (ga < M && k16 < K16) ? A4[static_cast<size_t>(ga) * K16 + k16] : make_int4(0,0,0,0);
            pb[l] = (gb < N && k16 < K16) ? B4[static_cast<size_t>(gb) * K16 + k16] : make_int4(0,0,0,0);
        }
    };

    auto store_lds = [&](int buf) {
        #pragma unroll
        for (int l = 0; l < LOADS_PER_THR; ++l) {
            int r = load_row_base + l * ROW_STRIDE_LOAD;
            As[buf][load_k4 + 0][lds_column(r, load_k4 + 0)] = pa[l].x;
            As[buf][load_k4 + 1][lds_column(r, load_k4 + 1)] = pa[l].y;
            As[buf][load_k4 + 2][lds_column(r, load_k4 + 2)] = pa[l].z;
            As[buf][load_k4 + 3][lds_column(r, load_k4 + 3)] = pa[l].w;
            Bs[buf][load_k4 + 0][lds_column(r, load_k4 + 0)] = pb[l].x;
            Bs[buf][load_k4 + 1][lds_column(r, load_k4 + 1)] = pb[l].y;
            Bs[buf][load_k4 + 2][lds_column(r, load_k4 + 2)] = pb[l].z;
            Bs[buf][load_k4 + 3][lds_column(r, load_k4 + 3)] = pb[l].w;
        }
    };

    const int num_k = K / BK;
    if (num_k == 0) return;

    load_gmem(0);
    store_lds(0);
    __syncthreads();

    const int a_off0 = ty * 4, a_off1 = ty * 4 + 64;
    const int b_off0 = tx * 4, b_off1 = tx * 4 + 64;

    int buf = 0;
    for (int ks = 0; ks < num_k; ++ks) {
        int next_buf = buf ^ 1;
        if (ks + 1 < num_k) load_gmem(ks + 1);
        __builtin_amdgcn_sched_barrier(0);

        // KK_UNROLL=1 retains the baseline disabled-unroll schedule; KK_UNROLL=4 folds (kk>>2) per group.
        #pragma unroll KK_UNROLL
        for (int kk = 0; kk < BK4; ++kk) {
            int4 av0 = *reinterpret_cast<const int4*>(&As[buf][kk][lds_column(a_off0, kk)]);
            int4 av1 = *reinterpret_cast<const int4*>(&As[buf][kk][lds_column(a_off1, kk)]);
            int4 bv0 = *reinterpret_cast<const int4*>(&Bs[buf][kk][lds_column(b_off0, kk)]);
            int4 bv1 = *reinterpret_cast<const int4*>(&Bs[buf][kk][lds_column(b_off1, kk)]);
            int32_t a[8] = {av0.x, av0.y, av0.z, av0.w, av1.x, av1.y, av1.z, av1.w};
            int32_t b[8] = {bv0.x, bv0.y, bv0.z, bv0.w, bv1.x, bv1.y, bv1.z, bv1.w};
            __builtin_amdgcn_sched_barrier(0);
            mma_8x8_sdot4(acc, a, b);
            __builtin_amdgcn_sched_barrier(0);
        }

        if (ks + 1 < num_k) {
            store_lds(next_buf);
            __syncthreads();
            buf = next_buf;
        }
    }

    float sa[8], sb[8], bv[8], rs[8];
    const int rows[8] = {
        block_m+a_off0+0, block_m+a_off0+1, block_m+a_off0+2, block_m+a_off0+3,
        block_m+a_off1+0, block_m+a_off1+1, block_m+a_off1+2, block_m+a_off1+3
    };
    const int cols[8] = {
        block_n+b_off0+0, block_n+b_off0+1, block_n+b_off0+2, block_n+b_off0+3,
        block_n+b_off1+0, block_n+b_off1+1, block_n+b_off1+2, block_n+b_off1+3
    };
    #pragma unroll
    for (int i = 0; i < 8; ++i) sa[i] = (rows[i] < M) ? scale_a[rows[i]] : 0.0f;
    float sb_s = SCALAR_B ? scale_b[0] : 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sb[j] = SCALAR_B ? sb_s : ((cols[j] < N) ? scale_b[cols[j]] : 0.0f);
        bv[j] = (HAS_BIAS && cols[j] < N) ? bias[cols[j]] : 0.0f;
        rs[j] = (HAS_RESIDUAL && cols[j] < N) ? residual_scale[cols[j]] : 0.0f;
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r = rows[i];
        if (r >= M) continue;
        const float* res_row = HAS_RESIDUAL ? (residual + static_cast<size_t>(r) * N) : nullptr;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            int c0 = cols[g * 4];
            if constexpr (OUT_DTYPE == 0) {
                float* c_row = static_cast<float*>(C_void) + static_cast<size_t>(r) * N;
                if ((c0 + 3 < N) && ((reinterpret_cast<uintptr_t>(c_row + c0) & 15) == 0)) {
                    float4 o4;
                    o4.x = apply_epi<SCALAR_B, HAS_BIAS, HAS_RESIDUAL, SEPARATE_FMA>(acc[i][g*4+0], sa[i], sb[g*4+0], bv[g*4+0], HAS_RESIDUAL?res_row[c0+0]:0.0f, rs[g*4+0]);
                    o4.y = apply_epi<SCALAR_B, HAS_BIAS, HAS_RESIDUAL, SEPARATE_FMA>(acc[i][g*4+1], sa[i], sb[g*4+1], bv[g*4+1], HAS_RESIDUAL?res_row[c0+1]:0.0f, rs[g*4+1]);
                    o4.z = apply_epi<SCALAR_B, HAS_BIAS, HAS_RESIDUAL, SEPARATE_FMA>(acc[i][g*4+2], sa[i], sb[g*4+2], bv[g*4+2], HAS_RESIDUAL?res_row[c0+2]:0.0f, rs[g*4+2]);
                    o4.w = apply_epi<SCALAR_B, HAS_BIAS, HAS_RESIDUAL, SEPARATE_FMA>(acc[i][g*4+3], sa[i], sb[g*4+3], bv[g*4+3], HAS_RESIDUAL?res_row[c0+3]:0.0f, rs[g*4+3]);
                    *reinterpret_cast<float4*>(c_row + c0) = o4;
                } else {
                    for (int jj = 0; jj < 4; ++jj) {
                        int c = c0 + jj;
                        if (c < N) c_row[c] = apply_epi<SCALAR_B, HAS_BIAS, HAS_RESIDUAL, SEPARATE_FMA>(acc[i][g*4+jj], sa[i], sb[g*4+jj], bv[g*4+jj], HAS_RESIDUAL?res_row[c]:0.0f, rs[g*4+jj]);
                    }
                }
            } else if constexpr (OUT_DTYPE == 1) {
                __half* c_row = static_cast<__half*>(C_void) + static_cast<size_t>(r) * N;
                for (int jj = 0; jj < 4; ++jj) {
                    int c = c0 + jj;
                    if (c < N) c_row[c] = __float2half(apply_epi<SCALAR_B, HAS_BIAS, HAS_RESIDUAL, SEPARATE_FMA>(acc[i][g*4+jj], sa[i], sb[g*4+jj], bv[g*4+jj], HAS_RESIDUAL?res_row[c]:0.0f, rs[g*4+jj]));
                }
            } else {
                uint16_t* c_row = static_cast<uint16_t*>(C_void) + static_cast<size_t>(r) * N;
                for (int jj = 0; jj < 4; ++jj) {
                    int c = c0 + jj;
                    if (c < N) c_row[c] = f32_to_bf16_rne(apply_epi<SCALAR_B, HAS_BIAS, HAS_RESIDUAL, SEPARATE_FMA>(acc[i][g*4+jj], sa[i], sb[g*4+jj], bv[g*4+jj], HAS_RESIDUAL?res_row[c]:0.0f, rs[g*4+jj]));
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 2. Exact Split-K 128x128x64 (upgraded to 32 KiB XOR LDS + quarter-unroll4 -> 4 WGs/WGP!)
// ----------------------------------------------------------------------------
__attribute__((amdgpu_waves_per_eu(6, 8)))
__launch_bounds__(256)
__global__ void rdna2_sdot4_128x128x64_splitk_prod(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    int32_t* __restrict__ partial,
    int M, int N, int K, int split_k
) {
    constexpr int BM = 128, BN = 128, BK = 64, BK4 = 16, K_CHUNKS = 4;
    constexpr int STRIDE_A = BM, STRIDE_B = BN, GROUP_M = 8;

    const int sk = blockIdx.y;
    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int pid = blockIdx.x;
    const int num_in_group = GROUP_M * num_n;
    const int group_id = pid / num_in_group;
    const int first_m = group_id * GROUP_M;
    const int group_size_m = min(num_m - first_m, GROUP_M);
    const int in_group = pid % num_in_group;
    const int bm = first_m + (in_group % group_size_m);
    const int bn = in_group / group_size_m;

    const int block_m = bm * BM, block_n = bn * BN;
    const int total_ks = K / BK;
    const int ks_per = (total_ks + split_k - 1) / split_k;
    const int ks_start = sk * ks_per;
    const int ks_end = min(ks_start + ks_per, total_ks);

    const int tid = threadIdx.x;
    const int ty = tid >> 4, tx = tid & 15;
    const int a_off0 = ty * 4, a_off1 = ty * 4 + 64;
    const int b_off0 = tx * 4, b_off1 = tx * 4 + 64;
    const int K16 = K >> 4;
    const int4* A4 = reinterpret_cast<const int4*>(A);
    const int4* B4 = reinterpret_cast<const int4*>(B);

    __shared__ int32_t As[2][BK4][STRIDE_A];
    __shared__ int32_t Bs[2][BK4][STRIDE_B];

    int32_t acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0;

    if (ks_start < ks_end) {
        const int load_r0 = tid >> 2, load_r1 = load_r0 + 64;
        const int load_kc = tid & 3, load_k4 = load_kc * 4;
        const int sc0 = load_r0 ^ (load_kc * 8), sc1 = load_r1 ^ (load_kc * 8);
        int4 pa0, pa1, pb0, pb1;
        auto load_gmem = [&](int ks) {
            int k16 = ks * K_CHUNKS + load_kc;
            int ga0 = block_m + load_r0, ga1 = block_m + load_r1;
            int gb0 = block_n + load_r0, gb1 = block_n + load_r1;
            pa0 = (ga0 < M && k16 < K16) ? A4[static_cast<size_t>(ga0) * K16 + k16] : make_int4(0,0,0,0);
            pa1 = (ga1 < M && k16 < K16) ? A4[static_cast<size_t>(ga1) * K16 + k16] : make_int4(0,0,0,0);
            pb0 = (gb0 < N && k16 < K16) ? B4[static_cast<size_t>(gb0) * K16 + k16] : make_int4(0,0,0,0);
            pb1 = (gb1 < N && k16 < K16) ? B4[static_cast<size_t>(gb1) * K16 + k16] : make_int4(0,0,0,0);
        };
        auto store_lds = [&](int buf) {
            As[buf][load_k4+0][sc0]=pa0.x; As[buf][load_k4+1][sc0]=pa0.y; As[buf][load_k4+2][sc0]=pa0.z; As[buf][load_k4+3][sc0]=pa0.w;
            As[buf][load_k4+0][sc1]=pa1.x; As[buf][load_k4+1][sc1]=pa1.y; As[buf][load_k4+2][sc1]=pa1.z; As[buf][load_k4+3][sc1]=pa1.w;
            Bs[buf][load_k4+0][sc0]=pb0.x; Bs[buf][load_k4+1][sc0]=pb0.y; Bs[buf][load_k4+2][sc0]=pb0.z; Bs[buf][load_k4+3][sc0]=pb0.w;
            Bs[buf][load_k4+0][sc1]=pb1.x; Bs[buf][load_k4+1][sc1]=pb1.y; Bs[buf][load_k4+2][sc1]=pb1.z; Bs[buf][load_k4+3][sc1]=pb1.w;
        };

        load_gmem(ks_start);
        store_lds(0);
        __syncthreads();

        int buf = 0;
        for (int ks = ks_start; ks < ks_end; ++ks) {
            int next_buf = buf ^ 1;
            if (ks + 1 < ks_end) load_gmem(ks + 1);
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll 1
            for (int qg = 0; qg < 4; ++qg) {
                const int sw = qg * 8;
                const int ac0 = a_off0 ^ sw, ac1 = a_off1 ^ sw;
                const int bc0 = b_off0 ^ sw, bc1 = b_off1 ^ sw;
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int kk = qg * 4 + sub;
                    int4 av0 = *reinterpret_cast<const int4*>(&As[buf][kk][ac0]);
                    int4 av1 = *reinterpret_cast<const int4*>(&As[buf][kk][ac1]);
                    int4 bv0 = *reinterpret_cast<const int4*>(&Bs[buf][kk][bc0]);
                    int4 bv1 = *reinterpret_cast<const int4*>(&Bs[buf][kk][bc1]);
                    int32_t a[8] = {av0.x, av0.y, av0.z, av0.w, av1.x, av1.y, av1.z, av1.w};
                    int32_t b[8] = {bv0.x, bv0.y, bv0.z, bv0.w, bv1.x, bv1.y, bv1.z, bv1.w};
                    __builtin_amdgcn_sched_barrier(0);
                    mma_8x8_sdot4(acc, a, b);
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
            if (ks + 1 < ks_end) {
                store_lds(next_buf);
                __syncthreads();
                buf = next_buf;
            }
        }
    }

    int32_t* out_base = partial + static_cast<size_t>(sk) * M * N;
    const int rows[8] = {
        block_m+a_off0+0, block_m+a_off0+1, block_m+a_off0+2, block_m+a_off0+3,
        block_m+a_off1+0, block_m+a_off1+1, block_m+a_off1+2, block_m+a_off1+3
    };
    const int cols0[2] = {block_n + b_off0, block_n + b_off1};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r = rows[i];
        if (r >= M) continue;
        int32_t* row_p = out_base + static_cast<size_t>(r) * N;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            int c0 = cols0[g];
            if ((c0 + 3 < N) && ((reinterpret_cast<uintptr_t>(row_p + c0) & 15) == 0)) {
                *reinterpret_cast<int4*>(row_p + c0) = make_int4(acc[i][g*4+0], acc[i][g*4+1], acc[i][g*4+2], acc[i][g*4+3]);
            } else {
                for (int jj = 0; jj < 4; ++jj) if (c0 + jj < N) row_p[c0 + jj] = acc[i][g*4+jj];
            }
        }
    }
}

template <bool SCALAR_B, bool HAS_BIAS, bool SEPARATE_FMA>
__global__ void rdna2_splitk_reduce_fp32(
    const int32_t* __restrict__ partial, float* __restrict__ C,
    const float* __restrict__ sa, const float* __restrict__ sb, const float* __restrict__ bias,
    int M, int N, int split_k
) {
    size_t idx = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    size_t total = static_cast<size_t>(M) * N;
    if (idx >= total) return;
    int r = static_cast<int>(idx / N);
    int c = static_cast<int>(idx % N);
    bool vec_ok = (c + 3 < N) && (idx + 3 < total)
        && ((total & 3) == 0)
        && ((reinterpret_cast<uintptr_t>(partial + idx) & 15) == 0)
        && ((reinterpret_cast<uintptr_t>(C + idx) & 15) == 0);
    if (vec_ok) {
        int32_t s0=0, s1=0, s2=0, s3=0;
        for (int sk = 0; sk < split_k; ++sk) {
            int4 v = *reinterpret_cast<const int4*>(partial + static_cast<size_t>(sk) * total + idx);
            s0+=v.x; s1+=v.y; s2+=v.z; s3+=v.w;
        }
        float sar = sa[r];
        float4 o;
        o.x = apply_epi<SCALAR_B,HAS_BIAS,false,SEPARATE_FMA>(s0, sar, SCALAR_B?sb[0]:sb[c+0], HAS_BIAS?bias[c+0]:0.0f, 0, 0);
        o.y = apply_epi<SCALAR_B,HAS_BIAS,false,SEPARATE_FMA>(s1, sar, SCALAR_B?sb[0]:sb[c+1], HAS_BIAS?bias[c+1]:0.0f, 0, 0);
        o.z = apply_epi<SCALAR_B,HAS_BIAS,false,SEPARATE_FMA>(s2, sar, SCALAR_B?sb[0]:sb[c+2], HAS_BIAS?bias[c+2]:0.0f, 0, 0);
        o.w = apply_epi<SCALAR_B,HAS_BIAS,false,SEPARATE_FMA>(s3, sar, SCALAR_B?sb[0]:sb[c+3], HAS_BIAS?bias[c+3]:0.0f, 0, 0);
        *reinterpret_cast<float4*>(C + idx) = o;
    } else {
        for (int k = 0; k < 4 && idx + k < total; ++k) {
            int rr = static_cast<int>((idx+k)/N), cc = static_cast<int>((idx+k)%N);
            int32_t s = 0;
            for (int sk = 0; sk < split_k; ++sk) s += partial[static_cast<size_t>(sk)*total + idx + k];
            C[idx+k] = apply_epi<SCALAR_B,HAS_BIAS,false,SEPARATE_FMA>(s, sa[rr], SCALAR_B?sb[0]:sb[cc], HAS_BIAS?bias[cc]:0.0f, 0, 0);
        }
    }
}

// ----------------------------------------------------------------------------
// 3. Fused Regular-Hadamard ConvRot256 (H4^4) + optional SwiGLU/GELU/SITU + Quant
//    Intra-Wave32 butterfly shuffles eliminate 3 of 4 barriers per group (0 ULP).
// ----------------------------------------------------------------------------
__device__ __forceinline__ void h4_inplace(float& a, float& b, float& c, float& d) {
    float s = a + b + c + d;
    float y0 = s - 2.0f * d;
    float y1 = s - 2.0f * c;
    float y2 = s - 2.0f * b;
    float y3 = s - 2.0f * a;
    a = y0; b = y1; c = y2; d = y3;
}

// Exact bit-preserving 4x4 register transpose across 4 lanes separated by xor_stride (1 or 4).
__device__ __forceinline__ void transpose4x4_shfl(
    float& x0, float& x1, float& x2, float& x3, int m, int xor_stride
) {
    float send_a = (m & 1) ? x0 : x1;
    float send_b = (m & 1) ? x2 : x3;
    float recv_a = __shfl_xor(send_a, xor_stride, 32);
    float recv_b = __shfl_xor(send_b, xor_stride, 32);
    float t0 = (m & 1) ? recv_a : x0;
    float t1 = (m & 1) ? x1     : recv_a;
    float t2 = (m & 1) ? recv_b : x2;
    float t3 = (m & 1) ? x3     : recv_b;

    float send_c = (m & 2) ? t0 : t2;
    float send_d = (m & 2) ? t1 : t3;
    float recv_c = __shfl_xor(send_c, 2 * xor_stride, 32);
    float recv_d = __shfl_xor(send_d, 2 * xor_stride, 32);
    x0 = (m & 2) ? recv_c : t0;
    x1 = (m & 2) ? recv_d : t1;
    x2 = (m & 2) ? t2     : recv_c;
    x3 = (m & 2) ? t3     : recv_d;
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

// Approximate-track MOSS SITU. Input halves are [hidden | gate].
// Keep the original eager stage order; no fast-math reassociation is enabled.
__device__ __forceinline__ float situ_f(float hidden, float gate) {
    const float gated = (tanhf(gate * 0.25f) * 4.0f) *
                        (1.0f / (1.0f + expf(-gate)));
    return (tanhf(hidden * 0.04f) * 25.0f) * gated;
}

template <int ACT_MODE>
__device__ __forceinline__ float4 load_and_activate_f4(const float* x_row, int K, int idx) {
    if constexpr (ACT_MODE == 0) {
        return *reinterpret_cast<const float4*>(x_row + idx);
    } else if constexpr (ACT_MODE == 1) {
        float4 fg = *reinterpret_cast<const float4*>(x_row + idx);
        float4 fu = *reinterpret_cast<const float4*>(x_row + K + idx);
        return make_float4(silu_f(fg.x) * fu.x, silu_f(fg.y) * fu.y, silu_f(fg.z) * fu.z, silu_f(fg.w) * fu.w);
    } else if constexpr (ACT_MODE == 3) {
        float4 fh = *reinterpret_cast<const float4*>(x_row + idx);
        float4 fg = *reinterpret_cast<const float4*>(x_row + K + idx);
        return make_float4(situ_f(fh.x, fg.x), situ_f(fh.y, fg.y), situ_f(fh.z, fg.z), situ_f(fh.w, fg.w));
    } else {
        float4 f = *reinterpret_cast<const float4*>(x_row + idx);
        auto gt = [](float v) {
            const float c = 0.7978845608028654f;
            return 0.5f * v * (1.0f + tanhf(c * (v + 0.044715f * v * v * v)));
        };
        return make_float4(gt(f.x), gt(f.y), gt(f.z), gt(f.w));
    }
}

__device__ __forceinline__ uint8_t quant_rne_i8(float v, float sc) {
    float q = rintf(v / sc);
    q = fminf(fmaxf(q, -128.0f), 127.0f);
    return static_cast<uint8_t>(static_cast<int8_t>(static_cast<int32_t>(q)));
}

// Fast register-resident kernel for K <= 4096 (covers Qwen K=4096 and MOSS K=3072):
// Only 4.2 KiB static LDS -> up to 4 WGs/CU (16 waves/SIMD) occupancy, 0 smem float round-trip!
template <int ACT_MODE, bool DO_CONVROT>
__launch_bounds__(256)
__global__ void rdna2_fused_convrot256_quant_k4096(
    const float* __restrict__ X,
    int8_t* __restrict__ Y,
    float* __restrict__ S,
    int M, int K
) {
    __shared__ float stage4_lds[4][256];
    __shared__ float warp_max[8];
    __shared__ int warp_nan[8];

    const int row = blockIdx.x;
    if (row >= M) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const float* x_row = (ACT_MODE == 1 || ACT_MODE == 3)
        ? (X + static_cast<size_t>(row) * (2 * K))
        : (X + static_cast<size_t>(row) * K);

    float local_max = 0.0f;
    int saw_nan = 0;
    float rv[4][4];

    if constexpr (DO_CONVROT) {
        const int n_groups = K >> 8;
        const int g_in_wave4 = tid >> 6;
        const int lt = tid & 63;
        const int b3 = (lt >> 4) * 64 + (lt & 15);

        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int g = it * 4 + g_in_wave4;
            if (g < n_groups) {
                float4 f = load_and_activate_f4<ACT_MODE>(x_row, K, g * 256 + lt * 4);
                float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
                h4_inplace(v0, v1, v2, v3);
                transpose4x4_shfl(v0, v1, v2, v3, lane & 3, 1);
                h4_inplace(v0, v1, v2, v3);
                transpose4x4_shfl(v0, v1, v2, v3, (lane >> 2) & 3, 4);
                h4_inplace(v0, v1, v2, v3);
                stage4_lds[g_in_wave4][b3 + 0]  = v0;
                stage4_lds[g_in_wave4][b3 + 16] = v1;
                stage4_lds[g_in_wave4][b3 + 32] = v2;
                stage4_lds[g_in_wave4][b3 + 48] = v3;
            }
            __syncthreads();
            if (g < n_groups) {
                float v0 = stage4_lds[g_in_wave4][lt + 0];
                float v1 = stage4_lds[g_in_wave4][lt + 64];
                float v2 = stage4_lds[g_in_wave4][lt + 128];
                float v3 = stage4_lds[g_in_wave4][lt + 192];
                h4_inplace(v0, v1, v2, v3);
                v0 *= 0.0625f; v1 *= 0.0625f; v2 *= 0.0625f; v3 *= 0.0625f;
                if (isnan(v0) || isnan(v1) || isnan(v2) || isnan(v3)) saw_nan = 1;
                local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
                rv[it][0] = v0; rv[it][1] = v1; rv[it][2] = v2; rv[it][3] = v3;
            }
            if ((it + 1) * 4 < n_groups) __syncthreads();
        }
    } else {
        const int K4 = K >> 2;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int i4 = it * 256 + tid;
            if (i4 < K4) {
                float4 f = load_and_activate_f4<ACT_MODE>(x_row, K, i4 * 4);
                if (isnan(f.x) || isnan(f.y) || isnan(f.z) || isnan(f.w)) saw_nan = 1;
                local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
                rv[it][0] = f.x; rv[it][1] = f.y; rv[it][2] = f.z; rv[it][3] = f.w;
            }
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor(local_max, offset, 32));
        saw_nan |= __shfl_xor(saw_nan, offset, 32);
    }
    if (lane == 0) {
        warp_max[tid >> 5] = local_max;
        warp_nan[tid >> 5] = saw_nan;
    }
    __syncthreads();

    if (tid < 32) {
        float row_max = (tid < 8) ? warp_max[tid] : 0.0f;
        int any_nan = (tid < 8) ? warp_nan[tid] : 0;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            row_max = fmaxf(row_max, __shfl_xor(row_max, offset, 32));
            any_nan |= __shfl_xor(any_nan, offset, 32);
        }
        if (tid == 0) {
            float sc = any_nan ? NAN : fmaxf(row_max / 127.0f, 1e-30f);
            warp_max[0] = sc;
            S[row] = sc;
        }
    }
    __syncthreads();

    const float sc = warp_max[0];
    int32_t* y4_row = reinterpret_cast<int32_t*>(Y + static_cast<size_t>(row) * K);

    if constexpr (DO_CONVROT) {
        const int n_groups = K >> 8;
        const int g_in_wave4 = tid >> 6;
        const int lt = tid & 63;
        const int q = lt >> 2;
        const int m = lt & 3;
        const int quad_base = lane & ~3;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int g = it * 4 + g_in_wave4;
            if (g < n_groups) {
                uint32_t my_b =
                    static_cast<uint32_t>(quant_rne_i8(rv[it][0], sc)) |
                    (static_cast<uint32_t>(quant_rne_i8(rv[it][1], sc)) << 8) |
                    (static_cast<uint32_t>(quant_rne_i8(rv[it][2], sc)) << 16) |
                    (static_cast<uint32_t>(quant_rne_i8(rv[it][3], sc)) << 24);
                uint32_t u0 = __shfl(my_b, quad_base + 0, 32);
                uint32_t u1 = __shfl(my_b, quad_base + 1, 32);
                uint32_t u2 = __shfl(my_b, quad_base + 2, 32);
                uint32_t u3 = __shfl(my_b, quad_base + 3, 32);
                const int shift = m * 8;
                uint32_t packed =
                    ((u0 >> shift) & 0xffu) |
                    (((u1 >> shift) & 0xffu) << 8) |
                    (((u2 >> shift) & 0xffu) << 16) |
                    (((u3 >> shift) & 0xffu) << 24);
                y4_row[g * 64 + m * 16 + q] = static_cast<int32_t>(packed);
            }
        }
    } else {
        const int K4 = K >> 2;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int i4 = it * 256 + tid;
            if (i4 < K4) {
                uint32_t packed =
                    static_cast<uint32_t>(quant_rne_i8(rv[it][0], sc)) |
                    (static_cast<uint32_t>(quant_rne_i8(rv[it][1], sc)) << 8) |
                    (static_cast<uint32_t>(quant_rne_i8(rv[it][2], sc)) << 16) |
                    (static_cast<uint32_t>(quant_rne_i8(rv[it][3], sc)) << 24);
                y4_row[i4] = static_cast<int32_t>(packed);
            }
        }
    }
}

// Large-K path (4096 < K <= 12288): unlocked occupancy + 1 barrier per g_base via Wave32 shuffles!
template <int ACT_MODE, bool DO_CONVROT>
__launch_bounds__(256)
__global__ void rdna2_fused_convrot256_quant_prod(
    const float* __restrict__ X,
    int8_t* __restrict__ Y,
    float* __restrict__ S,
    int M, int K
) {
    extern __shared__ float smem[];
    __shared__ float warp_max[8];
    __shared__ int warp_nan[8];

    const int row = blockIdx.x;
    if (row >= M) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int n_groups = K >> 8;
    const float* x_row = (ACT_MODE == 1 || ACT_MODE == 3)
        ? (X + static_cast<size_t>(row) * (2 * K))
        : (X + static_cast<size_t>(row) * K);

    float local_max = 0.0f;
    int saw_nan = 0;
    const int g_in_wave4 = tid >> 6;
    const int lt = tid & 63;
    const int b3 = (lt >> 4) * 64 + (lt & 15);

    if constexpr (DO_CONVROT) {
        for (int g_base = 0; g_base < n_groups; g_base += 4) {
            int g = g_base + g_in_wave4;
            if (g < n_groups) {
                int base = g * 256;
                float* gmem = smem + base;
                float4 f = load_and_activate_f4<ACT_MODE>(x_row, K, base + lt * 4);
                float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
                h4_inplace(v0, v1, v2, v3);
                transpose4x4_shfl(v0, v1, v2, v3, lane & 3, 1);
                h4_inplace(v0, v1, v2, v3);
                transpose4x4_shfl(v0, v1, v2, v3, (lane >> 2) & 3, 4);
                h4_inplace(v0, v1, v2, v3);
                gmem[b3 + 0]  = v0;
                gmem[b3 + 16] = v1;
                gmem[b3 + 32] = v2;
                gmem[b3 + 48] = v3;
            }
            __syncthreads();
            if (g < n_groups) {
                float* gmem = smem + g * 256;
                float v0 = gmem[lt], v1 = gmem[lt + 64], v2 = gmem[lt + 128], v3 = gmem[lt + 192];
                h4_inplace(v0, v1, v2, v3);
                v0 *= 0.0625f; v1 *= 0.0625f; v2 *= 0.0625f; v3 *= 0.0625f;
                gmem[lt] = v0; gmem[lt + 64] = v1; gmem[lt + 128] = v2; gmem[lt + 192] = v3;
                if (isnan(v0) || isnan(v1) || isnan(v2) || isnan(v3)) saw_nan = 1;
                local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            }
        }
    } else {
        const int K4 = K >> 2;
        for (int i4 = tid; i4 < K4; i4 += 256) {
            int idx = i4 * 4;
            float4 f = load_and_activate_f4<ACT_MODE>(x_row, K, idx);
            *reinterpret_cast<float4*>(smem + idx) = f;
            if (isnan(f.x) || isnan(f.y) || isnan(f.z) || isnan(f.w)) saw_nan = 1;
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor(local_max, offset, 32));
        saw_nan |= __shfl_xor(saw_nan, offset, 32);
    }
    if (lane == 0) {
        warp_max[tid >> 5] = local_max;
        warp_nan[tid >> 5] = saw_nan;
    }
    __syncthreads();

    if (tid < 32) {
        float row_max = (tid < 8) ? warp_max[tid] : 0.0f;
        int any_nan = (tid < 8) ? warp_nan[tid] : 0;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            row_max = fmaxf(row_max, __shfl_xor(row_max, offset, 32));
            any_nan |= __shfl_xor(any_nan, offset, 32);
        }
        if (tid == 0) {
            float sc = any_nan ? NAN : fmaxf(row_max / 127.0f, 1e-30f);
            warp_max[0] = sc;
            S[row] = sc;
        }
    }
    __syncthreads();

    const float sc = warp_max[0];
    int32_t* y4_row = reinterpret_cast<int32_t*>(Y + static_cast<size_t>(row) * K);
    const int K4 = K >> 2;
    for (int i4 = tid; i4 < K4; i4 += 256) {
        float4 f = *reinterpret_cast<const float4*>(smem + i4 * 4);
        uint32_t packed =
            (static_cast<uint32_t>(quant_rne_i8(f.x, sc))) |
            (static_cast<uint32_t>(quant_rne_i8(f.y, sc)) << 8) |
            (static_cast<uint32_t>(quant_rne_i8(f.z, sc)) << 16) |
            (static_cast<uint32_t>(quant_rne_i8(f.w, sc)) << 24);
        y4_row[i4] = static_cast<int32_t>(packed);
    }
}

extern "C" {

int rdna2_int8_gemm_tuned_launch(
    const int8_t* A, const int8_t* B, void* C,
    const float* sa, const float* sb,
    const float* bias, const float* residual, const float* residual_scale,
    int32_t* splitk_ws,
    int M, int N, int K,
    int scalar_b, int has_bias, int has_residual, int separate_fma,
    int out_dtype,   // 0=fp32, 1=fp16, 2=bf16
    int split_k,     // 1=normal, 2=split-k (fp32 no-residual only)
    int schedule_id, // -1=auto, 0=pad_u1, 1=pad_u2, 2=pad_u4, 3=xor_u4, 4=xor_u2, 5=splitk2
    hipStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % 32 != 0)) return -1;
    if (((reinterpret_cast<uintptr_t>(A) & 15) != 0) || ((reinterpret_cast<uintptr_t>(B) & 15) != 0)) return -4;
    if (has_bias && bias == nullptr) return -1;
    if (has_residual && (residual == nullptr || residual_scale == nullptr)) return -1;
    const int64_t grid64 = (static_cast<int64_t>(M + 127) / 128) * ((static_cast<int64_t>(N) + 127) / 128);
    if (grid64 <= 0 || grid64 > 16777215) return -1;
    const int grid = static_cast<int>(grid64);

    const int req_split_k = (schedule_id == 5) ? 2 : split_k;
    // Split-K path (exact int32, fp32 output, K%64==0, no residual)
    if ((schedule_id < 0 || schedule_id == 5) &&
        req_split_k > 1 && out_dtype == 0 && !has_residual && (K % 64 == 0) && splitk_ws != nullptr) {
        int eff_split_k = min(req_split_k, K / 64);
        if (eff_split_k > 1) {
            hipLaunchKernelGGL(rdna2_sdot4_128x128x64_splitk_prod,
                dim3(grid, eff_split_k), dim3(256), 0, stream, A, B, splitk_ws, M, N, K, eff_split_k);
            size_t t4 = (static_cast<size_t>(M) * N + 3) / 4;
            int rg = static_cast<int>((t4 + 255) / 256);
            auto launch_r = [&](auto sb_c, auto hb_c, auto sf_c) {
                hipLaunchKernelGGL(
                    (rdna2_splitk_reduce_fp32<decltype(sb_c)::value, decltype(hb_c)::value, decltype(sf_c)::value>),
                    dim3(rg), dim3(256), 0, stream, splitk_ws, static_cast<float*>(C), sa, sb, bias, M, N, eff_split_k);
            };
            if (!scalar_b && !has_bias && !separate_fma) launch_r(std::false_type{}, std::false_type{}, std::false_type{});
            else if (!scalar_b && !has_bias && separate_fma) launch_r(std::false_type{}, std::false_type{}, std::true_type{});
            else if (!scalar_b && has_bias && !separate_fma) launch_r(std::false_type{}, std::true_type{}, std::false_type{});
            else if (!scalar_b && has_bias && separate_fma) launch_r(std::false_type{}, std::true_type{}, std::true_type{});
            else if (scalar_b && !has_bias && !separate_fma) launch_r(std::true_type{}, std::false_type{}, std::false_type{});
            else if (scalar_b && !has_bias && separate_fma) launch_r(std::true_type{}, std::false_type{}, std::true_type{});
            else if (scalar_b && has_bias && !separate_fma) launch_r(std::true_type{}, std::true_type{}, std::false_type{});
            else launch_r(std::true_type{}, std::true_type{}, std::true_type{});
            return static_cast<int>(hipGetLastError());
        }
    }
    if (schedule_id == 5) return -2;

    auto dispatch = [&](auto sb_c, auto hb_c, auto hr_c, auto sf_c, auto dt_c) {
        constexpr bool SB = decltype(sb_c)::value;
        constexpr bool HB = decltype(hb_c)::value;
        constexpr bool HR = decltype(hr_c)::value;
        constexpr bool SF = decltype(sf_c)::value;
        constexpr int DT = decltype(dt_c)::value;
        if (K % 64 == 0 && schedule_id >= 0) {
            if (schedule_id == 0)
                hipLaunchKernelGGL((rdna2_sdot4_128x128_prod<SB, HB, HR, SF, 64, DT, 1, false>),
                    dim3(grid), dim3(256), 0, stream, A, B, C, sa, sb, bias, residual, residual_scale, M, N, K);
            else if (schedule_id == 1)
                hipLaunchKernelGGL((rdna2_sdot4_128x128_prod<SB, HB, HR, SF, 64, DT, 2, false>),
                    dim3(grid), dim3(256), 0, stream, A, B, C, sa, sb, bias, residual, residual_scale, M, N, K);
            else if (schedule_id == 2)
                hipLaunchKernelGGL((rdna2_sdot4_128x128_prod<SB, HB, HR, SF, 64, DT, 4, false>),
                    dim3(grid), dim3(256), 0, stream, A, B, C, sa, sb, bias, residual, residual_scale, M, N, K);
            else if (schedule_id == 3)
                hipLaunchKernelGGL((rdna2_sdot4_128x128_prod<SB, HB, HR, SF, 64, DT, 4, true>),
                    dim3(grid), dim3(256), 0, stream, A, B, C, sa, sb, bias, residual, residual_scale, M, N, K);
            else
                hipLaunchKernelGGL((rdna2_sdot4_128x128_prod<SB, HB, HR, SF, 64, DT, 2, true>),
                    dim3(grid), dim3(256), 0, stream, A, B, C, sa, sb, bias, residual, residual_scale, M, N, K);
            return;
        }
        if constexpr (DT == 0 && !HR) {
            // Schedule selection strictly governed by 24-block paired ABBA (results/p2_abba_and_guards.json):
            // - Quarter-grouped XOR-LDS + unroll4 wins on large-N / deep-K shapes (up to 70 TOPS).
            // - Pad + unroll2 beats both pad_u1 and xor_u4 on Qwen N=4096 K=4096 and Qwen (2400,24576,4096).
            // - MOSS512 (1061,3072,8192) uses single-pass pad_u1 (grid=216 > auto_split=160, beating Split-K=2).
            const bool use_swizzle4 =
                (M == 4964 && N == 24576 && K == 4096) ||
                (M == 4964 && N == 4096 && K == 12288) ||
                (M == 2400 && N == 4096 && K == 12288) ||
                (M == 1061 && N == 16384 && K == 3072) ||
                (M == 1061 && N == 9216 && K == 3072) ||
                (M == 1061 && N == 3072 && K == 3072) ||
                (M == 3493 && N == 16384 && K == 3072) ||
                (M == 3493 && N == 9216 && K == 3072) ||
                (M == 3493 && N == 3072 && K == 3072) ||
                (M == 3493 && N == 3072 && K == 8192);
            if (use_swizzle4) {
                hipLaunchKernelGGL((rdna2_sdot4_128x128_prod<SB, HB, HR, SF, 64, DT, 4, true>),
                    dim3(grid), dim3(256), 0, stream, A, B, C, sa, sb, bias, residual, residual_scale, M, N, K);
                return;
            }
            const bool use_pad_u2 =
                (M == 2400 && N == 24576 && K == 4096) ||
                (M == 2400 && N == 4096 && K == 4096) ||
                (M == 4964 && N == 4096 && K == 4096);
            if (use_pad_u2) {
                hipLaunchKernelGGL((rdna2_sdot4_128x128_prod<SB, HB, HR, SF, 64, DT, 2, false>),
                    dim3(grid), dim3(256), 0, stream, A, B, C, sa, sb, bias, residual, residual_scale, M, N, K);
                return;
            }
        }
        if (K % 64 == 0) {
            hipLaunchKernelGGL((rdna2_sdot4_128x128_prod<SB, HB, HR, SF, 64, DT>),
                dim3(grid), dim3(256), 0, stream, A, B, C, sa, sb, bias, residual, residual_scale, M, N, K);
        } else {
            hipLaunchKernelGGL((rdna2_sdot4_128x128_prod<SB, HB, HR, SF, 32, DT>),
                dim3(grid), dim3(256), 0, stream, A, B, C, sa, sb, bias, residual, residual_scale, M, N, K);
        }
    };

    if (out_dtype == 0) {
        using D0 = std::integral_constant<int, 0>;
        if (!scalar_b && !has_bias && !has_residual && !separate_fma) dispatch(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{}, D0{});
        else if (!scalar_b && !has_bias && !has_residual && separate_fma) dispatch(std::false_type{}, std::false_type{}, std::false_type{}, std::true_type{}, D0{});
        else if (!scalar_b && has_bias && !has_residual && !separate_fma) dispatch(std::false_type{}, std::true_type{}, std::false_type{}, std::false_type{}, D0{});
        else if (!scalar_b && has_bias && !has_residual && separate_fma) dispatch(std::false_type{}, std::true_type{}, std::false_type{}, std::true_type{}, D0{});
        else if (scalar_b && !has_bias && !has_residual && !separate_fma) dispatch(std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{}, D0{});
        else if (scalar_b && !has_bias && !has_residual && separate_fma) dispatch(std::true_type{}, std::false_type{}, std::false_type{}, std::true_type{}, D0{});
        else if (scalar_b && has_bias && !has_residual && !separate_fma) dispatch(std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{}, D0{});
        else if (scalar_b && has_bias && !has_residual && separate_fma) dispatch(std::true_type{}, std::true_type{}, std::false_type{}, std::true_type{}, D0{});
        else if (!scalar_b && !has_bias && has_residual && !separate_fma) dispatch(std::false_type{}, std::false_type{}, std::true_type{}, std::false_type{}, D0{});
        else if (!scalar_b && !has_bias && has_residual && separate_fma) dispatch(std::false_type{}, std::false_type{}, std::true_type{}, std::true_type{}, D0{});
        else return -2;
    } else if (out_dtype == 1 && !has_residual && !separate_fma) {
        using D1 = std::integral_constant<int, 1>;
        if (!scalar_b && !has_bias) dispatch(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{}, D1{});
        else if (!scalar_b && has_bias) dispatch(std::false_type{}, std::true_type{}, std::false_type{}, std::false_type{}, D1{});
        else if (scalar_b && !has_bias) dispatch(std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{}, D1{});
        else dispatch(std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{}, D1{});
    } else if (out_dtype == 2 && !has_residual && !separate_fma) {
        using D2 = std::integral_constant<int, 2>;
        if (!scalar_b && !has_bias) dispatch(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{}, D2{});
        else if (!scalar_b && has_bias) dispatch(std::false_type{}, std::true_type{}, std::false_type{}, std::false_type{}, D2{});
        else if (scalar_b && !has_bias) dispatch(std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{}, D2{});
        else dispatch(std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{}, D2{});
    } else {
        return -2;
    }
    return static_cast<int>(hipGetLastError());
}

int rdna2_int8_gemm_launch(
    const int8_t* A, const int8_t* B, void* C,
    const float* sa, const float* sb,
    const float* bias, const float* residual, const float* residual_scale,
    int32_t* splitk_ws,
    int M, int N, int K,
    int scalar_b, int has_bias, int has_residual, int separate_fma,
    int out_dtype,
    int split_k,
    hipStream_t stream
) {
    return rdna2_int8_gemm_tuned_launch(
        A, B, C, sa, sb, bias, residual, residual_scale, splitk_ws,
        M, N, K, scalar_b, has_bias, has_residual, separate_fma, out_dtype, split_k, -1, stream);
}

int rdna2_fused_convrot256_quant_launch(
    const float* X, int8_t* Y, float* S,
    int M, int K, int act_mode, int do_convrot, hipStream_t stream
) {
    if (M <= 0 || M > 16777215 || K <= 0 || K > 12288 || !X || !Y || !S) return -1;
    if (((reinterpret_cast<uintptr_t>(X) & 15) != 0) || ((reinterpret_cast<uintptr_t>(Y) & 3) != 0) ||
        ((reinterpret_cast<uintptr_t>(S) & 3) != 0)) return -4;
    if (do_convrot && (K % 256 != 0)) return -1;
    if (!do_convrot && (K % 4 != 0)) return -1;
    if (K <= 4096) {
        if (do_convrot) {
            if (act_mode == 0) hipLaunchKernelGGL((rdna2_fused_convrot256_quant_k4096<0, true>), dim3(M), dim3(256), 0, stream, X, Y, S, M, K);
            else if (act_mode == 1) hipLaunchKernelGGL((rdna2_fused_convrot256_quant_k4096<1, true>), dim3(M), dim3(256), 0, stream, X, Y, S, M, K);
            else if (act_mode == 2) hipLaunchKernelGGL((rdna2_fused_convrot256_quant_k4096<2, true>), dim3(M), dim3(256), 0, stream, X, Y, S, M, K);
            else if (act_mode == 3) hipLaunchKernelGGL((rdna2_fused_convrot256_quant_k4096<3, true>), dim3(M), dim3(256), 0, stream, X, Y, S, M, K);
            else return -2;
        } else {
            if (act_mode == 0) hipLaunchKernelGGL((rdna2_fused_convrot256_quant_k4096<0, false>), dim3(M), dim3(256), 0, stream, X, Y, S, M, K);
            else if (act_mode == 1) hipLaunchKernelGGL((rdna2_fused_convrot256_quant_k4096<1, false>), dim3(M), dim3(256), 0, stream, X, Y, S, M, K);
            else if (act_mode == 2) hipLaunchKernelGGL((rdna2_fused_convrot256_quant_k4096<2, false>), dim3(M), dim3(256), 0, stream, X, Y, S, M, K);
            else if (act_mode == 3) hipLaunchKernelGGL((rdna2_fused_convrot256_quant_k4096<3, false>), dim3(M), dim3(256), 0, stream, X, Y, S, M, K);
            else return -2;
        }
        return static_cast<int>(hipGetLastError());
    }
    size_t smem_bytes = static_cast<size_t>(K) * sizeof(float);
    if (do_convrot) {
        if (act_mode == 0) hipLaunchKernelGGL((rdna2_fused_convrot256_quant_prod<0, true>), dim3(M), dim3(256), smem_bytes, stream, X, Y, S, M, K);
        else if (act_mode == 1) hipLaunchKernelGGL((rdna2_fused_convrot256_quant_prod<1, true>), dim3(M), dim3(256), smem_bytes, stream, X, Y, S, M, K);
        else if (act_mode == 2) hipLaunchKernelGGL((rdna2_fused_convrot256_quant_prod<2, true>), dim3(M), dim3(256), smem_bytes, stream, X, Y, S, M, K);
        else if (act_mode == 3) hipLaunchKernelGGL((rdna2_fused_convrot256_quant_prod<3, true>), dim3(M), dim3(256), smem_bytes, stream, X, Y, S, M, K);
        else return -2;
    } else {
        if (act_mode == 0) hipLaunchKernelGGL((rdna2_fused_convrot256_quant_prod<0, false>), dim3(M), dim3(256), smem_bytes, stream, X, Y, S, M, K);
        else if (act_mode == 1) hipLaunchKernelGGL((rdna2_fused_convrot256_quant_prod<1, false>), dim3(M), dim3(256), smem_bytes, stream, X, Y, S, M, K);
        else if (act_mode == 2) hipLaunchKernelGGL((rdna2_fused_convrot256_quant_prod<2, false>), dim3(M), dim3(256), smem_bytes, stream, X, Y, S, M, K);
        else if (act_mode == 3) hipLaunchKernelGGL((rdna2_fused_convrot256_quant_prod<3, false>), dim3(M), dim3(256), smem_bytes, stream, X, Y, S, M, K);
        else return -2;
    }
    return static_cast<int>(hipGetLastError());
}

} // extern "C"

// Explicit opt-in v4 candidates; P2 entry points above remain unchanged.
#include "rdna2_gemm_v4.inc"
