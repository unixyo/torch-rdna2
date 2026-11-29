// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// Selected Idol-only noncausal D64 attention candidates: Flash BM128/BN128,
// Sage v2 BM128/BN64 with unroll2 + zero-copy strided BSHD/qkv-unbind entry points.
// General causal/masked paths use v3.
// Baseline v2 source/library are intentionally preserved for honest E2E A/B.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>
#include <limits.h>
#include <type_traits>

// ============================================================================
// RDNA2 (gfx1030) Wave32 SageAttention & Exact FP16 FlashAttention v2/v3 (D=64)
// BM=128, BN=64, 256 threads (8 waves), K/V traffic HALVED vs BM=64!
// Each thread holds 8 Q rows (2 halves of 4 rows) x 4 cols -> 32 accumulators.
// P_s[64][34] is reused across the two Q halves, keeping LDS <= 30.8 KiB (<32 KiB
// -> 2 workgroups/CU = 16 waves/CU)!
// ============================================================================

typedef __fp16 half2_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ int32_t sdot4_i8(int32_t a, int32_t b, int32_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    return c;
#endif
}

__device__ __forceinline__ float fdot2_f16(half2_t a, half2_t b, float c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_fdot2(a, b, c, false);
#else
    return c;
#endif
}

__device__ __forceinline__ half2_t pack_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const half2_t*>(&h);
}

__device__ __forceinline__ float idol_bf16_to_f32(uint16_t b) {
    if ((b & 0x7fffu) > 0x7f80u) return __uint_as_float(0x7fc00000u);
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}
__device__ __forceinline__ uint16_t idol_f32_to_bf16_rne(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16);
}

template<int DTYPE>
__device__ __forceinline__ __half2 idol_ld2_h2(const void* base, size_t elem_off) {
    if constexpr (DTYPE == 0) {
        float2 f = *reinterpret_cast<const float2*>(static_cast<const float*>(base) + elem_off);
        return __floats2half2_rn(f.x, f.y);
    } else if constexpr (DTYPE == 1) {
        return *reinterpret_cast<const __half2*>(static_cast<const __half*>(base) + elem_off);
    } else {
        uint32_t raw = *reinterpret_cast<const uint32_t*>(static_cast<const uint16_t*>(base) + elem_off);
        return __floats2half2_rn(idol_bf16_to_f32(static_cast<uint16_t>(raw & 0xffffu)),
                                 idol_bf16_to_f32(static_cast<uint16_t>(raw >> 16)));
    }
}

template<int DTYPE>
__device__ __forceinline__ uint2 idol_ld4_u2(const void* base, size_t elem_off) {
    __half2 a = idol_ld2_h2<DTYPE>(base, elem_off);
    __half2 b = idol_ld2_h2<DTYPE>(base, elem_off + 2);
    return make_uint2(__builtin_bit_cast(uint32_t, a), __builtin_bit_cast(uint32_t, b));
}

template<int DTYPE>
__device__ __forceinline__ float idol_ld1_via_f16(const void* base, size_t elem_off) {
    if constexpr (DTYPE == 0) {
        return __half2float(__float2half_rn(*(static_cast<const float*>(base) + elem_off)));
    } else if constexpr (DTYPE == 1) {
        return __half2float(*(static_cast<const __half*>(base) + elem_off));
    } else {
        return __half2float(__float2half_rn(idol_bf16_to_f32(*(static_cast<const uint16_t*>(base) + elem_off))));
    }
}

template<int OUT_DTYPE>
__device__ __forceinline__ void idol_st4_h2_pair(void* base, size_t elem_off, __half2 h01, __half2 h23) {
    if constexpr (OUT_DTYPE == 0) {
        float2 f01 = __half22float2(h01);
        float2 f23 = __half22float2(h23);
        *reinterpret_cast<float4*>(static_cast<float*>(base) + elem_off) = make_float4(f01.x, f01.y, f23.x, f23.y);
    } else if constexpr (OUT_DTYPE == 1) {
        *reinterpret_cast<uint2*>(static_cast<__half*>(base) + elem_off) =
            make_uint2(__builtin_bit_cast(uint32_t, h01), __builtin_bit_cast(uint32_t, h23));
    } else {
        float2 f01 = __half22float2(h01);
        float2 f23 = __half22float2(h23);
        uint32_t b01 = static_cast<uint32_t>(idol_f32_to_bf16_rne(f01.x)) |
                       (static_cast<uint32_t>(idol_f32_to_bf16_rne(f01.y)) << 16);
        uint32_t b23 = static_cast<uint32_t>(idol_f32_to_bf16_rne(f23.x)) |
                       (static_cast<uint32_t>(idol_f32_to_bf16_rne(f23.y)) << 16);
        *reinterpret_cast<uint2*>(static_cast<uint16_t*>(base) + elem_off) = make_uint2(b01, b23);
    }
}

// Coalesced pack for strided D=64 tensors (V alone for Sage, or K+V in 1 launch for Flash)
// into dense [B*H, NK, 64] FP16 scratch so 97x tile reuse stays inside Infinity Cache.
template<int DTYPE, bool PACK_TWO>
__launch_bounds__(256)
__global__ void rdna2_idol_pack_d64_f16(
    const void* __restrict__ src0, size_t s0_b, size_t s0_h, size_t s0_s,
    const void* __restrict__ src1, size_t s1_b, size_t s1_h, size_t s1_s,
    __half* __restrict__ dst0, __half* __restrict__ dst1,
    int H, int NK
) {
    const int s = blockIdx.x;
    if (s >= NK) return;
    const int tid = threadIdx.x;
    const int h = blockIdx.y * 16 + (tid >> 4);
    if (h >= H) return;
    const int col = (tid & 15) * 4;
    const int b = PACK_TWO ? (blockIdx.z >> 1) : blockIdx.z;
    const bool second = PACK_TWO && ((blockIdx.z & 1) != 0);

    const void* src = second ? src1 : src0;
    const size_t sb = second ? s1_b : s0_b;
    const size_t sh = second ? s1_h : s0_h;
    const size_t ss = second ? s1_s : s0_s;
    const size_t off = static_cast<size_t>(b) * sb + static_cast<size_t>(h) * sh +
                       static_cast<size_t>(s) * ss + col;
    uint2 u = idol_ld4_u2<DTYPE>(src, off);

    __half* dst = second ? dst1 : dst0;
    const size_t bh = static_cast<size_t>(b) * H + h;
    *reinterpret_cast<uint2*>(dst + (bh * NK + s) * 64 + col) = u;
}

// Per-block (64 tokens) INT8 Quantization (reused for K=64 and Q=64 blocks)
__launch_bounds__(256)
__global__ void rdna2_idol_quant_block64_d64_v3(
    const __half* __restrict__ X,
    int8_t* __restrict__ Xq,
    float* __restrict__ Xs,
    int N, int n_blocks, float pre_scale, bool is_query
) {
    const int blk = blockIdx.x;
    const int bh = blockIdx.y;
    const int tid = threadIdx.x;
    const int row0 = blk * 64;
    const size_t base_bh = static_cast<size_t>(bh) * N * 64;
    __shared__ float smem[64 * 64];
    __shared__ float wmax[8];
    __shared__ int wbad[8];
    int invalid = 0;

    const int r = tid >> 2;
    const int c4 = (tid & 3) * 16;
    int gr = row0 + r;

    float lmax = 0.0f;
    if (gr < N) {
        const __half2* src = reinterpret_cast<const __half2*>(X + base_bh + static_cast<size_t>(gr) * 64 + c4);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 f = __half22float2(src[i]);
            f.x *= pre_scale; f.y *= pre_scale;
            invalid |= !isfinite(f.x) || !isfinite(f.y);
            f.x = isfinite(f.x) ? f.x : 0.0f;
            f.y = isfinite(f.y) ? f.y : 0.0f;
            smem[r * 64 + c4 + i * 2 + 0] = f.x;
            smem[r * 64 + c4 + i * 2 + 1] = f.y;
            lmax = fmaxf(lmax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) smem[r * 64 + c4 + i] = 0.0f;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor(lmax, off, 32));
        invalid |= __shfl_xor(invalid, off, 32);
    }
    if ((tid & 31) == 0) { wmax[tid >> 5] = lmax; wbad[tid >> 5] = invalid; }
    __syncthreads();

    float bmax = (tid < 8) ? wmax[tid] : 0.0f;
    int bad = (tid < 8) ? wbad[tid] : 0;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        bmax = fmaxf(bmax, __shfl_xor(bmax, off, 32));
        bad |= __shfl_xor(bad, off, 32);
    }
    if (tid == 0) {
        float sc = fmaxf(bmax / 127.0f, 1e-7f);
        wmax[0] = sc;
        Xs[static_cast<size_t>(bh) * n_blocks + blk] = bad ? (is_query ? -sc : NAN) : sc;
    }
    __syncthreads();

    if (gr < N) {
        float inv_sc = 1.0f / wmax[0];
        int32_t* dst = reinterpret_cast<int32_t*>(Xq + base_bh + static_cast<size_t>(gr) * 64 + c4);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            auto qf = [&](float v) -> uint8_t {
                float q = nearbyintf(v * inv_sc);
                q = fminf(fmaxf(q, -127.0f), 127.0f);
                return static_cast<uint8_t>(static_cast<int8_t>(static_cast<int32_t>(q)));
            };
            int off = r * 64 + c4 + g * 4;
            uint32_t p =
                (static_cast<uint32_t>(qf(smem[off+0]))) |
                (static_cast<uint32_t>(qf(smem[off+1])) << 8) |
                (static_cast<uint32_t>(qf(smem[off+2])) << 16) |
                (static_cast<uint32_t>(qf(smem[off+3])) << 24);
            dst[g] = static_cast<int32_t>(p);
        }
    }
}

// Direct strided Q/K quantizer (eliminates q.contiguous() and k.contiguous() launches & copies; 0 ULP vs v3).
template<int DTYPE>
__launch_bounds__(256)
__global__ void rdna2_idol_quant_block64_d64_v3_strided(
    const void* __restrict__ X, size_t x_sb, size_t x_sh, size_t x_ss, int H,
    int8_t* __restrict__ Xq, float* __restrict__ Xs,
    int N, int n_blocks, float pre_scale, bool is_query
) {
    const int blk = blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / H, h = bh % H;
    const int tid = threadIdx.x;
    const int row0 = blk * 64;
    const size_t x_bh_base = static_cast<size_t>(b) * x_sb + static_cast<size_t>(h) * x_sh;
    const size_t dst_bh = static_cast<size_t>(bh) * N * 64;
    __shared__ float smem[64 * 64];
    __shared__ float wmax[8];
    __shared__ int wbad[8];
    int invalid = 0;

    const int r = tid >> 2;
    const int c4 = (tid & 3) * 16;
    const int gr = row0 + r;

    float lmax = 0.0f;
    if (gr < N) {
        const size_t row_off = x_bh_base + static_cast<size_t>(gr) * x_ss + c4;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            __half2 hv = idol_ld2_h2<DTYPE>(X, row_off + i * 2);
            float2 f = __half22float2(hv);
            f.x *= pre_scale; f.y *= pre_scale;
            invalid |= !isfinite(f.x) || !isfinite(f.y);
            f.x = isfinite(f.x) ? f.x : 0.0f;
            f.y = isfinite(f.y) ? f.y : 0.0f;
            smem[r * 64 + c4 + i * 2 + 0] = f.x;
            smem[r * 64 + c4 + i * 2 + 1] = f.y;
            lmax = fmaxf(lmax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) smem[r * 64 + c4 + i] = 0.0f;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor(lmax, off, 32));
        invalid |= __shfl_xor(invalid, off, 32);
    }
    if ((tid & 31) == 0) { wmax[tid >> 5] = lmax; wbad[tid >> 5] = invalid; }
    __syncthreads();

    float bmax = (tid < 8) ? wmax[tid] : 0.0f;
    int bad = (tid < 8) ? wbad[tid] : 0;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        bmax = fmaxf(bmax, __shfl_xor(bmax, off, 32));
        bad |= __shfl_xor(bad, off, 32);
    }
    if (tid == 0) {
        float sc = fmaxf(bmax / 127.0f, 1e-7f);
        wmax[0] = sc;
        Xs[static_cast<size_t>(bh) * n_blocks + blk] = bad ? (is_query ? -sc : NAN) : sc;
    }
    __syncthreads();

    if (gr < N) {
        float inv_sc = 1.0f / wmax[0];
        int32_t* dst = reinterpret_cast<int32_t*>(Xq + dst_bh + static_cast<size_t>(gr) * 64 + c4);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            auto qf = [&](float v) -> uint8_t {
                float q = nearbyintf(v * inv_sc);
                q = fminf(fmaxf(q, -127.0f), 127.0f);
                return static_cast<uint8_t>(static_cast<int8_t>(static_cast<int32_t>(q)));
            };
            int off = r * 64 + c4 + g * 4;
            uint32_t p =
                (static_cast<uint32_t>(qf(smem[off+0]))) |
                (static_cast<uint32_t>(qf(smem[off+1])) << 8) |
                (static_cast<uint32_t>(qf(smem[off+2])) << 16) |
                (static_cast<uint32_t>(qf(smem[off+3])) << 24);
            dst[g] = static_cast<int32_t>(p);
        }
    }
}

// ============================================================================
// Kernel 2: SageAttention BM=128, BN=64, D=64 (2-half P_s reuse -> 30,208 B LDS!)
// ============================================================================
__attribute__((amdgpu_waves_per_eu(6, 8)))
__launch_bounds__(256)
__global__ void rdna2_idol_sage_d64_v3_fwd(
    const int8_t* __restrict__ Qq,
    const int8_t* __restrict__ Kq,
    const __half* __restrict__ OriginalQ,
    const __half* __restrict__ V,
    const float* __restrict__ Qs,
    const float* __restrict__ Ks,
    __half* __restrict__ O,
    int NQ, int NK, int n_qblk64, int n_kblk64
) {
    constexpr int BM = 128, BN = 64, D = 64;
    const int qblk128 = blockIdx.x;
    const int bh = blockIdx.y;
    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;

    const int q_start = qblk128 * BM;
    const size_t q_base = static_cast<size_t>(bh) * NQ * D;
    const size_t k_base = static_cast<size_t>(bh) * NK * D;

    __shared__ int32_t Q_s[16][132];
    __shared__ int32_t K_s[16][68];
    __shared__ half2_t V_s[32][68];
    __shared__ half2_t P_s[64][34];

    {
        const int lr = tid >> 2;
        const int lc = (tid & 3) * 4;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int r_loc = h * 64 + lr;
            int gr = q_start + r_loc;
            int4 v = (gr < NQ)
                ? *reinterpret_cast<const int4*>(Qq + q_base + static_cast<size_t>(gr) * D + lc * 4)
                : make_int4(0, 0, 0, 0);
            Q_s[lc + 0][r_loc] = v.x;
            Q_s[lc + 1][r_loc] = v.y;
            Q_s[lc + 2][r_loc] = v.z;
            Q_s[lc + 3][r_loc] = v.w;
        }
    }

    const int qb0 = qblk128 * 2;
    const int qb1 = min(qb0 + 1, n_qblk64 - 1);
    const float signed_scale0 = Qs[static_cast<size_t>(bh) * n_qblk64 + qb0];
    const float signed_scale1 = Qs[static_cast<size_t>(bh) * n_qblk64 + qb1];
    const float q_scale0 = fabsf(signed_scale0), q_scale1 = fabsf(signed_scale1);
    bool badq0[4]={}, badq1[4]={};
    if (signed_scale0 < 0.0f || signed_scale1 < 0.0f) {
        #pragma unroll
        for (int i=0;i<4;++i) {
            const int r0=q_start+ty*4+i,r1=r0+64;
            if (signed_scale0<0.0f && r0<NQ)
                for(int d=0;d<D;++d) badq0[i] |= !isfinite(__half2float(OriginalQ[q_base+static_cast<size_t>(r0)*D+d]));
            if (signed_scale1<0.0f && r1<NQ)
                for(int d=0;d<D;++d) badq1[i] |= !isfinite(__half2float(OriginalQ[q_base+static_cast<size_t>(r1)*D+d]));
        }
    }

    float m0[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float l0[4] = {0, 0, 0, 0};
    float m1[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float l1[4] = {0, 0, 0, 0};
    float acc0[4][4], acc1[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) { acc0[i][j] = 0.0f; acc1[i][j] = 0.0f; }

    const int q_off0 = ty * 4;
    const int q_off1 = 64 + ty * 4;
    const int k_off = tx * 4;
    const int klr = tid >> 2, klc = (tid & 3) * 4;
    const int vrp = tid >> 3, vc = (tid & 7) * 8;

    __syncthreads();

    for (int kb = 0; kb < n_kblk64; ++kb) {
        const int k_start = kb * BN;
        {
            int gr = k_start + klr;
            int4 kv = (gr < NK)
                ? *reinterpret_cast<const int4*>(Kq + k_base + static_cast<size_t>(gr) * D + klc * 4)
                : make_int4(0, 0, 0, 0);
            K_s[klc + 0][klr] = kv.x; K_s[klc + 1][klr] = kv.y;
            K_s[klc + 2][klr] = kv.z; K_s[klc + 3][klr] = kv.w;
        }
        {
            int r0 = k_start + 2 * vrp, r1 = r0 + 1;
            int4 v0 = (r0 < NK) ? *reinterpret_cast<const int4*>(V + k_base + static_cast<size_t>(r0) * D + vc) : make_int4(0,0,0,0);
            int4 v1 = (r1 < NK) ? *reinterpret_cast<const int4*>(V + k_base + static_cast<size_t>(r1) * D + vc) : make_int4(0,0,0,0);
            const __half* h0 = reinterpret_cast<const __half*>(&v0);
            const __half* h1 = reinterpret_cast<const __half*>(&v1);
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                __half2 p2 = __halves2half2(h0[d], h1[d]);
                V_s[vrp][vc + d] = *reinterpret_cast<const half2_t*>(&p2);
            }
        }
        __syncthreads();

        const float ks = Ks[static_cast<size_t>(bh) * n_kblk64 + kb];

        int32_t s0_i[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
        int32_t s1_i[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
        #pragma unroll 2
        for (int kk = 0; kk < 16; ++kk) {
            int4 qv0 = *reinterpret_cast<const int4*>(&Q_s[kk][q_off0]);
            int4 qv1 = *reinterpret_cast<const int4*>(&Q_s[kk][q_off1]);
            int4 kv  = *reinterpret_cast<const int4*>(&K_s[kk][k_off]);
            int32_t ka[4] = {kv.x, kv.y, kv.z, kv.w};
            int32_t qa0[4] = {qv0.x, qv0.y, qv0.z, qv0.w};
            int32_t qa1[4] = {qv1.x, qv1.y, qv1.z, qv1.w};
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s0_i[i][j] = sdot4_i8(qa0[i], ka[j], s0_i[i][j]);
                    s1_i[i][j] = sdot4_i8(qa1[i], ka[j], s1_i[i][j]);
                }
            __builtin_amdgcn_sched_barrier(0);
        }

        const float qks0 = q_scale0 * ks;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float r0 = (k_start + k_off + 0 < NK) ? (badq0[i] ? NAN : static_cast<float>(s0_i[i][0]) * qks0) : -INFINITY;
            float r1 = (k_start + k_off + 1 < NK) ? (badq0[i] ? NAN : static_cast<float>(s0_i[i][1]) * qks0) : -INFINITY;
            float r2 = (k_start + k_off + 2 < NK) ? (badq0[i] ? NAN : static_cast<float>(s0_i[i][2]) * qks0) : -INFINITY;
            float r3 = (k_start + k_off + 3 < NK) ? (badq0[i] ? NAN : static_cast<float>(s0_i[i][3]) * qks0) : -INFINITY;
            float rm = fmaxf(fmaxf(r0, r1), fmaxf(r2, r3));
            rm = fmaxf(rm, __shfl_xor(rm, 8, 16)); rm = fmaxf(rm, __shfl_xor(rm, 4, 16));
            rm = fmaxf(rm, __shfl_xor(rm, 2, 16)); rm = fmaxf(rm, __shfl_xor(rm, 1, 16));
            float mn = fmaxf(m0[i], rm);
            float al = exp2f(m0[i] - mn);
            float p0 = exp2f(r0 - mn), p1 = exp2f(r1 - mn), p2 = exp2f(r2 - mn), p3 = exp2f(r3 - mn);
            float rs = (p0 + p1) + (p2 + p3);
            rs += __shfl_xor(rs, 8, 16); rs += __shfl_xor(rs, 4, 16);
            rs += __shfl_xor(rs, 2, 16); rs += __shfl_xor(rs, 1, 16);
            l0[i] = l0[i] * al + rs; m0[i] = mn;
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc0[i][j] *= al;
            P_s[q_off0 + i][tx * 2 + 0] = pack_h2(p0, p1);
            P_s[q_off0 + i][tx * 2 + 1] = pack_h2(p2, p3);
        }
        __syncthreads();

        #pragma unroll 2
        for (int k2 = 0; k2 < 32; ++k2) {
            half2_t p0 = P_s[q_off0+0][k2], p1 = P_s[q_off0+1][k2], p2 = P_s[q_off0+2][k2], p3 = P_s[q_off0+3][k2];
            half2_t v0 = V_s[k2][k_off+0], v1 = V_s[k2][k_off+1], v2 = V_s[k2][k_off+2], v3 = V_s[k2][k_off+3];
            acc0[0][0]=fdot2_f16(p0,v0,acc0[0][0]); acc0[0][1]=fdot2_f16(p0,v1,acc0[0][1]);
            acc0[0][2]=fdot2_f16(p0,v2,acc0[0][2]); acc0[0][3]=fdot2_f16(p0,v3,acc0[0][3]);
            acc0[1][0]=fdot2_f16(p1,v0,acc0[1][0]); acc0[1][1]=fdot2_f16(p1,v1,acc0[1][1]);
            acc0[1][2]=fdot2_f16(p1,v2,acc0[1][2]); acc0[1][3]=fdot2_f16(p1,v3,acc0[1][3]);
            acc0[2][0]=fdot2_f16(p2,v0,acc0[2][0]); acc0[2][1]=fdot2_f16(p2,v1,acc0[2][1]);
            acc0[2][2]=fdot2_f16(p2,v2,acc0[2][2]); acc0[2][3]=fdot2_f16(p2,v3,acc0[2][3]);
            acc0[3][0]=fdot2_f16(p3,v0,acc0[3][0]); acc0[3][1]=fdot2_f16(p3,v1,acc0[3][1]);
            acc0[3][2]=fdot2_f16(p3,v2,acc0[3][2]); acc0[3][3]=fdot2_f16(p3,v3,acc0[3][3]);
        }
        __syncthreads();

        const float qks1 = q_scale1 * ks;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float r0 = (k_start + k_off + 0 < NK) ? (badq1[i] ? NAN : static_cast<float>(s1_i[i][0]) * qks1) : -INFINITY;
            float r1 = (k_start + k_off + 1 < NK) ? (badq1[i] ? NAN : static_cast<float>(s1_i[i][1]) * qks1) : -INFINITY;
            float r2 = (k_start + k_off + 2 < NK) ? (badq1[i] ? NAN : static_cast<float>(s1_i[i][2]) * qks1) : -INFINITY;
            float r3 = (k_start + k_off + 3 < NK) ? (badq1[i] ? NAN : static_cast<float>(s1_i[i][3]) * qks1) : -INFINITY;
            float rm = fmaxf(fmaxf(r0, r1), fmaxf(r2, r3));
            rm = fmaxf(rm, __shfl_xor(rm, 8, 16)); rm = fmaxf(rm, __shfl_xor(rm, 4, 16));
            rm = fmaxf(rm, __shfl_xor(rm, 2, 16)); rm = fmaxf(rm, __shfl_xor(rm, 1, 16));
            float mn = fmaxf(m1[i], rm);
            float al = exp2f(m1[i] - mn);
            float p0 = exp2f(r0 - mn), p1 = exp2f(r1 - mn), p2 = exp2f(r2 - mn), p3 = exp2f(r3 - mn);
            float rs = (p0 + p1) + (p2 + p3);
            rs += __shfl_xor(rs, 8, 16); rs += __shfl_xor(rs, 4, 16);
            rs += __shfl_xor(rs, 2, 16); rs += __shfl_xor(rs, 1, 16);
            l1[i] = l1[i] * al + rs; m1[i] = mn;
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc1[i][j] *= al;
            P_s[q_off0 + i][tx * 2 + 0] = pack_h2(p0, p1);
            P_s[q_off0 + i][tx * 2 + 1] = pack_h2(p2, p3);
        }
        __syncthreads();

        #pragma unroll 2
        for (int k2 = 0; k2 < 32; ++k2) {
            half2_t p0 = P_s[q_off0+0][k2], p1 = P_s[q_off0+1][k2], p2 = P_s[q_off0+2][k2], p3 = P_s[q_off0+3][k2];
            half2_t v0 = V_s[k2][k_off+0], v1 = V_s[k2][k_off+1], v2 = V_s[k2][k_off+2], v3 = V_s[k2][k_off+3];
            acc1[0][0]=fdot2_f16(p0,v0,acc1[0][0]); acc1[0][1]=fdot2_f16(p0,v1,acc1[0][1]);
            acc1[0][2]=fdot2_f16(p0,v2,acc1[0][2]); acc1[0][3]=fdot2_f16(p0,v3,acc1[0][3]);
            acc1[1][0]=fdot2_f16(p1,v0,acc1[1][0]); acc1[1][1]=fdot2_f16(p1,v1,acc1[1][1]);
            acc1[1][2]=fdot2_f16(p1,v2,acc1[1][2]); acc1[1][3]=fdot2_f16(p1,v3,acc1[1][3]);
            acc1[2][0]=fdot2_f16(p2,v0,acc1[2][0]); acc1[2][1]=fdot2_f16(p2,v1,acc1[2][1]);
            acc1[2][2]=fdot2_f16(p2,v2,acc1[2][2]); acc1[2][3]=fdot2_f16(p2,v3,acc1[2][3]);
            acc1[3][0]=fdot2_f16(p3,v0,acc1[3][0]); acc1[3][1]=fdot2_f16(p3,v1,acc1[3][1]);
            acc1[3][2]=fdot2_f16(p3,v2,acc1[3][2]); acc1[3][3]=fdot2_f16(p3,v3,acc1[3][3]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int gr0 = q_start + q_off0 + i;
        if (gr0 < NQ) {
            float inv = 1.0f / l0[i];
            __half* o = O + q_base + static_cast<size_t>(gr0) * D + k_off;
            *reinterpret_cast<__half2*>(o + 0) = __floats2half2_rn(acc0[i][0] * inv, acc0[i][1] * inv);
            *reinterpret_cast<__half2*>(o + 2) = __floats2half2_rn(acc0[i][2] * inv, acc0[i][3] * inv);
        }
        int gr1 = q_start + q_off1 + i;
        if (gr1 < NQ) {
            float inv = 1.0f / l1[i];
            __half* o = O + q_base + static_cast<size_t>(gr1) * D + k_off;
            *reinterpret_cast<__half2*>(o + 0) = __floats2half2_rn(acc1[i][0] * inv, acc1[i][1] * inv);
            *reinterpret_cast<__half2*>(o + 2) = __floats2half2_rn(acc1[i][2] * inv, acc1[i][3] * inv);
        }
    }
}

// Strided Q NaN-check + direct BSHD O write for Idol Sage (eliminates out.permute().contiguous() too).
template<int Q_DTYPE, int OUT_DTYPE>
__attribute__((amdgpu_waves_per_eu(6, 8)))
__launch_bounds__(256)
__global__ void rdna2_idol_sage_d64_v3_strided_fwd(
    const int8_t* __restrict__ Qq,
    const int8_t* __restrict__ Kq,
    const void* __restrict__ OriginalQ, size_t q_sb, size_t q_sh, size_t q_ss,
    const __half* __restrict__ V,
    const float* __restrict__ Qs,
    const float* __restrict__ Ks,
    void* __restrict__ O, size_t o_sb, size_t o_sh, size_t o_ss,
    int H, int NQ, int NK, int n_qblk64, int n_kblk64
) {
    constexpr int BM = 128, BN = 64, D = 64;
    const int qblk128 = blockIdx.x;
    const int bh = blockIdx.y;
    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;

    const int q_start = qblk128 * BM;
    const size_t q_base = static_cast<size_t>(bh) * NQ * D;
    const size_t k_base = static_cast<size_t>(bh) * NK * D;

    __shared__ int32_t Q_s[16][132];
    __shared__ int32_t K_s[16][68];
    __shared__ half2_t V_s[32][68];
    __shared__ half2_t P_s[64][34];

    {
        const int lr = tid >> 2;
        const int lc = (tid & 3) * 4;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int r_loc = h * 64 + lr;
            int gr = q_start + r_loc;
            int4 v = (gr < NQ)
                ? *reinterpret_cast<const int4*>(Qq + q_base + static_cast<size_t>(gr) * D + lc * 4)
                : make_int4(0, 0, 0, 0);
            Q_s[lc + 0][r_loc] = v.x;
            Q_s[lc + 1][r_loc] = v.y;
            Q_s[lc + 2][r_loc] = v.z;
            Q_s[lc + 3][r_loc] = v.w;
        }
    }

    const int qb0 = qblk128 * 2;
    const int qb1 = min(qb0 + 1, n_qblk64 - 1);
    const float signed_scale0 = Qs[static_cast<size_t>(bh) * n_qblk64 + qb0];
    const float signed_scale1 = Qs[static_cast<size_t>(bh) * n_qblk64 + qb1];
    const float q_scale0 = fabsf(signed_scale0), q_scale1 = fabsf(signed_scale1);
    bool badq0[4]={}, badq1[4]={};
    if (signed_scale0 < 0.0f || signed_scale1 < 0.0f) {
        const int b = bh / H, hd = bh % H;
        const size_t q_bh = static_cast<size_t>(b) * q_sb + static_cast<size_t>(hd) * q_sh;
        #pragma unroll
        for (int i=0;i<4;++i) {
            const int r0=q_start+ty*4+i,r1=r0+64;
            if (signed_scale0<0.0f && r0<NQ)
                for(int d=0;d<D;++d) badq0[i] |= !isfinite(idol_ld1_via_f16<Q_DTYPE>(OriginalQ, q_bh + static_cast<size_t>(r0)*q_ss + d));
            if (signed_scale1<0.0f && r1<NQ)
                for(int d=0;d<D;++d) badq1[i] |= !isfinite(idol_ld1_via_f16<Q_DTYPE>(OriginalQ, q_bh + static_cast<size_t>(r1)*q_ss + d));
        }
    }

    float m0[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float l0[4] = {0, 0, 0, 0};
    float m1[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float l1[4] = {0, 0, 0, 0};
    float acc0[4][4], acc1[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) { acc0[i][j] = 0.0f; acc1[i][j] = 0.0f; }

    const int q_off0 = ty * 4;
    const int q_off1 = 64 + ty * 4;
    const int k_off = tx * 4;
    const int klr = tid >> 2, klc = (tid & 3) * 4;
    const int vrp = tid >> 3, vc = (tid & 7) * 8;

    __syncthreads();

    for (int kb = 0; kb < n_kblk64; ++kb) {
        const int k_start = kb * BN;
        {
            int gr = k_start + klr;
            int4 kv = (gr < NK)
                ? *reinterpret_cast<const int4*>(Kq + k_base + static_cast<size_t>(gr) * D + klc * 4)
                : make_int4(0, 0, 0, 0);
            K_s[klc + 0][klr] = kv.x; K_s[klc + 1][klr] = kv.y;
            K_s[klc + 2][klr] = kv.z; K_s[klc + 3][klr] = kv.w;
        }
        {
            int r0 = k_start + 2 * vrp, r1 = r0 + 1;
            int4 v0 = (r0 < NK) ? *reinterpret_cast<const int4*>(V + k_base + static_cast<size_t>(r0) * D + vc) : make_int4(0,0,0,0);
            int4 v1 = (r1 < NK) ? *reinterpret_cast<const int4*>(V + k_base + static_cast<size_t>(r1) * D + vc) : make_int4(0,0,0,0);
            const __half* h0 = reinterpret_cast<const __half*>(&v0);
            const __half* h1 = reinterpret_cast<const __half*>(&v1);
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                __half2 p2 = __halves2half2(h0[d], h1[d]);
                V_s[vrp][vc + d] = *reinterpret_cast<const half2_t*>(&p2);
            }
        }
        __syncthreads();

        const float ks = Ks[static_cast<size_t>(bh) * n_kblk64 + kb];

        int32_t s0_i[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
        int32_t s1_i[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
        #pragma unroll 2
        for (int kk = 0; kk < 16; ++kk) {
            int4 qv0 = *reinterpret_cast<const int4*>(&Q_s[kk][q_off0]);
            int4 qv1 = *reinterpret_cast<const int4*>(&Q_s[kk][q_off1]);
            int4 kv  = *reinterpret_cast<const int4*>(&K_s[kk][k_off]);
            int32_t ka[4] = {kv.x, kv.y, kv.z, kv.w};
            int32_t qa0[4] = {qv0.x, qv0.y, qv0.z, qv0.w};
            int32_t qa1[4] = {qv1.x, qv1.y, qv1.z, qv1.w};
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s0_i[i][j] = sdot4_i8(qa0[i], ka[j], s0_i[i][j]);
                    s1_i[i][j] = sdot4_i8(qa1[i], ka[j], s1_i[i][j]);
                }
            __builtin_amdgcn_sched_barrier(0);
        }

        const float qks0 = q_scale0 * ks;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float r0 = (k_start + k_off + 0 < NK) ? (badq0[i] ? NAN : static_cast<float>(s0_i[i][0]) * qks0) : -INFINITY;
            float r1 = (k_start + k_off + 1 < NK) ? (badq0[i] ? NAN : static_cast<float>(s0_i[i][1]) * qks0) : -INFINITY;
            float r2 = (k_start + k_off + 2 < NK) ? (badq0[i] ? NAN : static_cast<float>(s0_i[i][2]) * qks0) : -INFINITY;
            float r3 = (k_start + k_off + 3 < NK) ? (badq0[i] ? NAN : static_cast<float>(s0_i[i][3]) * qks0) : -INFINITY;
            float rm = fmaxf(fmaxf(r0, r1), fmaxf(r2, r3));
            rm = fmaxf(rm, __shfl_xor(rm, 8, 16)); rm = fmaxf(rm, __shfl_xor(rm, 4, 16));
            rm = fmaxf(rm, __shfl_xor(rm, 2, 16)); rm = fmaxf(rm, __shfl_xor(rm, 1, 16));
            float mn = fmaxf(m0[i], rm);
            float al = exp2f(m0[i] - mn);
            float p0 = exp2f(r0 - mn), p1 = exp2f(r1 - mn), p2 = exp2f(r2 - mn), p3 = exp2f(r3 - mn);
            float rs = (p0 + p1) + (p2 + p3);
            rs += __shfl_xor(rs, 8, 16); rs += __shfl_xor(rs, 4, 16);
            rs += __shfl_xor(rs, 2, 16); rs += __shfl_xor(rs, 1, 16);
            l0[i] = l0[i] * al + rs; m0[i] = mn;
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc0[i][j] *= al;
            P_s[q_off0 + i][tx * 2 + 0] = pack_h2(p0, p1);
            P_s[q_off0 + i][tx * 2 + 1] = pack_h2(p2, p3);
        }
        __syncthreads();

        #pragma unroll 2
        for (int k2 = 0; k2 < 32; ++k2) {
            half2_t p0 = P_s[q_off0+0][k2], p1 = P_s[q_off0+1][k2], p2 = P_s[q_off0+2][k2], p3 = P_s[q_off0+3][k2];
            half2_t v0 = V_s[k2][k_off+0], v1 = V_s[k2][k_off+1], v2 = V_s[k2][k_off+2], v3 = V_s[k2][k_off+3];
            acc0[0][0]=fdot2_f16(p0,v0,acc0[0][0]); acc0[0][1]=fdot2_f16(p0,v1,acc0[0][1]);
            acc0[0][2]=fdot2_f16(p0,v2,acc0[0][2]); acc0[0][3]=fdot2_f16(p0,v3,acc0[0][3]);
            acc0[1][0]=fdot2_f16(p1,v0,acc0[1][0]); acc0[1][1]=fdot2_f16(p1,v1,acc0[1][1]);
            acc0[1][2]=fdot2_f16(p1,v2,acc0[1][2]); acc0[1][3]=fdot2_f16(p1,v3,acc0[1][3]);
            acc0[2][0]=fdot2_f16(p2,v0,acc0[2][0]); acc0[2][1]=fdot2_f16(p2,v1,acc0[2][1]);
            acc0[2][2]=fdot2_f16(p2,v2,acc0[2][2]); acc0[2][3]=fdot2_f16(p2,v3,acc0[2][3]);
            acc0[3][0]=fdot2_f16(p3,v0,acc0[3][0]); acc0[3][1]=fdot2_f16(p3,v1,acc0[3][1]);
            acc0[3][2]=fdot2_f16(p3,v2,acc0[3][2]); acc0[3][3]=fdot2_f16(p3,v3,acc0[3][3]);
        }
        __syncthreads();

        const float qks1 = q_scale1 * ks;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float r0 = (k_start + k_off + 0 < NK) ? (badq1[i] ? NAN : static_cast<float>(s1_i[i][0]) * qks1) : -INFINITY;
            float r1 = (k_start + k_off + 1 < NK) ? (badq1[i] ? NAN : static_cast<float>(s1_i[i][1]) * qks1) : -INFINITY;
            float r2 = (k_start + k_off + 2 < NK) ? (badq1[i] ? NAN : static_cast<float>(s1_i[i][2]) * qks1) : -INFINITY;
            float r3 = (k_start + k_off + 3 < NK) ? (badq1[i] ? NAN : static_cast<float>(s1_i[i][3]) * qks1) : -INFINITY;
            float rm = fmaxf(fmaxf(r0, r1), fmaxf(r2, r3));
            rm = fmaxf(rm, __shfl_xor(rm, 8, 16)); rm = fmaxf(rm, __shfl_xor(rm, 4, 16));
            rm = fmaxf(rm, __shfl_xor(rm, 2, 16)); rm = fmaxf(rm, __shfl_xor(rm, 1, 16));
            float mn = fmaxf(m1[i], rm);
            float al = exp2f(m1[i] - mn);
            float p0 = exp2f(r0 - mn), p1 = exp2f(r1 - mn), p2 = exp2f(r2 - mn), p3 = exp2f(r3 - mn);
            float rs = (p0 + p1) + (p2 + p3);
            rs += __shfl_xor(rs, 8, 16); rs += __shfl_xor(rs, 4, 16);
            rs += __shfl_xor(rs, 2, 16); rs += __shfl_xor(rs, 1, 16);
            l1[i] = l1[i] * al + rs; m1[i] = mn;
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc1[i][j] *= al;
            P_s[q_off0 + i][tx * 2 + 0] = pack_h2(p0, p1);
            P_s[q_off0 + i][tx * 2 + 1] = pack_h2(p2, p3);
        }
        __syncthreads();

        #pragma unroll 2
        for (int k2 = 0; k2 < 32; ++k2) {
            half2_t p0 = P_s[q_off0+0][k2], p1 = P_s[q_off0+1][k2], p2 = P_s[q_off0+2][k2], p3 = P_s[q_off0+3][k2];
            half2_t v0 = V_s[k2][k_off+0], v1 = V_s[k2][k_off+1], v2 = V_s[k2][k_off+2], v3 = V_s[k2][k_off+3];
            acc1[0][0]=fdot2_f16(p0,v0,acc1[0][0]); acc1[0][1]=fdot2_f16(p0,v1,acc1[0][1]);
            acc1[0][2]=fdot2_f16(p0,v2,acc1[0][2]); acc1[0][3]=fdot2_f16(p0,v3,acc1[0][3]);
            acc1[1][0]=fdot2_f16(p1,v0,acc1[1][0]); acc1[1][1]=fdot2_f16(p1,v1,acc1[1][1]);
            acc1[1][2]=fdot2_f16(p1,v2,acc1[1][2]); acc1[1][3]=fdot2_f16(p1,v3,acc1[1][3]);
            acc1[2][0]=fdot2_f16(p2,v0,acc1[2][0]); acc1[2][1]=fdot2_f16(p2,v1,acc1[2][1]);
            acc1[2][2]=fdot2_f16(p2,v2,acc1[2][2]); acc1[2][3]=fdot2_f16(p2,v3,acc1[2][3]);
            acc1[3][0]=fdot2_f16(p3,v0,acc1[3][0]); acc1[3][1]=fdot2_f16(p3,v1,acc1[3][1]);
            acc1[3][2]=fdot2_f16(p3,v2,acc1[3][2]); acc1[3][3]=fdot2_f16(p3,v3,acc1[3][3]);
        }
        __syncthreads();
    }

    const int b = bh / H, hd = bh % H;
    const size_t o_bh = static_cast<size_t>(b) * o_sb + static_cast<size_t>(hd) * o_sh;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int gr0 = q_start + q_off0 + i;
        if (gr0 < NQ) {
            float inv = 1.0f / l0[i];
            __half2 h01 = __floats2half2_rn(acc0[i][0] * inv, acc0[i][1] * inv);
            __half2 h23 = __floats2half2_rn(acc0[i][2] * inv, acc0[i][3] * inv);
            idol_st4_h2_pair<OUT_DTYPE>(O, o_bh + static_cast<size_t>(gr0) * o_ss + k_off, h01, h23);
        }
        int gr1 = q_start + q_off1 + i;
        if (gr1 < NQ) {
            float inv = 1.0f / l1[i];
            __half2 h01 = __floats2half2_rn(acc1[i][0] * inv, acc1[i][1] * inv);
            __half2 h23 = __floats2half2_rn(acc1[i][2] * inv, acc1[i][3] * inv);
            idol_st4_h2_pair<OUT_DTYPE>(O, o_bh + static_cast<size_t>(gr1) * o_ss + k_off, h01, h23);
        }
    }
}

// BN128 experiment: halve softmax/barrier iterations and reuse each Q operand
// across twice as many K columns. P remains in LDS; output accumulators stay FP32.
__attribute__((amdgpu_waves_per_eu(4,8)))
__launch_bounds__(256)
__global__ void rdna2_idol_flash_d64_v3_fwd(
    const __half* __restrict__ Q,const __half* __restrict__ K,
    const __half* __restrict__ V,__half* __restrict__ O,float* __restrict__ LSE,
    int NQ,int NK,float sm_scale_log2e) {
    constexpr int BM=128,BN=128,D=64;
    const int tid=threadIdx.x,ty=tid>>4,tx=tid&15;
    const int qs0=blockIdx.x*BM,bh=blockIdx.y;
    const size_t qb=static_cast<size_t>(bh)*NQ*D,kb0=static_cast<size_t>(bh)*NK*D;
    const int qo=ty*4,ko=tx*8,vo=tx*4;
    const int lr=tid>>2,lc=(tid&3)*8;
    const int rp=tid>>3,vc=(tid&7)*8;
    __shared__ half2_t Qs[32][132];
    __shared__ half2_t KV[64*68];
    __shared__ half2_t P[64][66];
    #pragma unroll
    for(int h=0;h<2;++h) {
        const int r=h*64+lr,gr=qs0+r;
        #pragma unroll
        for(int j=0;j<8;++j)
            Qs[lc+j][r]=gr<NQ?*reinterpret_cast<const half2_t*>(Q+qb+static_cast<size_t>(gr)*D+(lc+j)*2):pack_h2(0,0);
    }
    float m[2][4],l[2][4],acc[2][4][4];
    #pragma unroll
    for(int h=0;h<2;++h)
        #pragma unroll
        for(int i=0;i<4;++i) {
            m[h][i]=-INFINITY;l[h][i]=0;
            #pragma unroll
            for(int j=0;j<4;++j)acc[h][i][j]=0;
        }
    __syncthreads();
    for(int tile=0;tile<(NK+127)/128;++tile) {
        const int kstart=tile*BN;
        #pragma unroll
        for(int h=0;h<2;++h) {
            const int r=h*64+lr,gr=kstart+r;
            #pragma unroll
            for(int j=0;j<8;++j)
                KV[(lc+j)*132+r]=gr<NK?*reinterpret_cast<const half2_t*>(K+kb0+static_cast<size_t>(gr)*D+(lc+j)*2):pack_h2(0,0);
        }
        __syncthreads();
        float scores[2][4][8]={};
        #pragma nounroll
        for(int d=0;d<32;++d) {
            half2_t av[2][4],bv[8];
            #pragma unroll
            for(int h=0;h<2;++h)
                #pragma unroll
                for(int i=0;i<4;++i)av[h][i]=Qs[d][h*64+qo+i];
            #pragma unroll
            for(int j=0;j<8;++j)bv[j]=KV[d*132+ko+j];
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for(int h=0;h<2;++h)
                #pragma unroll
                for(int i=0;i<4;++i)
                    #pragma unroll
                    for(int j=0;j<8;++j)scores[h][i][j]=fdot2_f16(av[h][i],bv[j],scores[h][i][j]);
            __builtin_amdgcn_sched_barrier(0);
        }
        int4 vv0[2],vv1[2];
        #pragma unroll
        for(int p=0;p<2;++p) {
            const int r0=kstart+2*(rp+p*32),r1=r0+1;
            vv0[p]=r0<NK?*reinterpret_cast<const int4*>(V+kb0+static_cast<size_t>(r0)*D+vc):make_int4(0,0,0,0);
            vv1[p]=r1<NK?*reinterpret_cast<const int4*>(V+kb0+static_cast<size_t>(r1)*D+vc):make_int4(0,0,0,0);
        }
        #pragma unroll
        for(int h=0;h<2;++h) {
            #pragma unroll
            for(int i=0;i<4;++i) {
                float p[8],rm=-INFINITY;
                #pragma unroll
                for(int j=0;j<8;++j) {
                    p[j]=kstart+ko+j<NK?scores[h][i][j]*sm_scale_log2e:-INFINITY;
                    rm=fmaxf(rm,p[j]);
                }
                rm=fmaxf(rm,__shfl_xor(rm,8,16));rm=fmaxf(rm,__shfl_xor(rm,4,16));
                rm=fmaxf(rm,__shfl_xor(rm,2,16));rm=fmaxf(rm,__shfl_xor(rm,1,16));
                const float mn=fmaxf(m[h][i],rm),al=exp2f(m[h][i]-mn);
                #pragma unroll
                for(int j=0;j<8;++j)p[j]=exp2f(p[j]-mn);
                float sum=((p[0]+p[1])+(p[2]+p[3]))+((p[4]+p[5])+(p[6]+p[7]));
                sum+=__shfl_xor(sum,8,16);sum+=__shfl_xor(sum,4,16);
                sum+=__shfl_xor(sum,2,16);sum+=__shfl_xor(sum,1,16);
                l[h][i]=l[h][i]*al+sum;m[h][i]=mn;
                #pragma unroll
                for(int j=0;j<4;++j) {
                    acc[h][i][j]*=al;
                    P[qo+i][tx*4+j]=pack_h2(p[2*j],p[2*j+1]);
                }
            }
            __syncthreads();
            if(h==0) {
                #pragma unroll
                for(int p=0;p<2;++p) {
                    const __half* a=reinterpret_cast<const __half*>(&vv0[p]);
                    const __half* b=reinterpret_cast<const __half*>(&vv1[p]);
                    #pragma unroll
                    for(int j=0;j<8;++j) {
                        const __half2 v=__halves2half2(a[j],b[j]);
                        KV[(rp+p*32)*68+vc+j]=*reinterpret_cast<const half2_t*>(&v);
                    }
                }
                __syncthreads();
            }
            #pragma nounroll
            for(int k2=0;k2<64;++k2) {
                half2_t a[4],b[4];
                #pragma unroll
                for(int i=0;i<4;++i) {a[i]=P[qo+i][k2];b[i]=KV[k2*68+vo+i];}
                #pragma unroll
                for(int i=0;i<4;++i)
                    #pragma unroll
                    for(int j=0;j<4;++j)acc[h][i][j]=fdot2_f16(a[i],b[j],acc[h][i][j]);
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for(int h=0;h<2;++h)
        #pragma unroll
        for(int i=0;i<4;++i) {
            const int r=qs0+h*64+qo+i;
            if(r<NQ) {
                const float inv=1.0f/l[h][i];
                __half* o=O+qb+static_cast<size_t>(r)*D+vo;
                *reinterpret_cast<__half2*>(o)=__floats2half2_rn(acc[h][i][0]*inv,acc[h][i][1]*inv);
                *reinterpret_cast<__half2*>(o+2)=__floats2half2_rn(acc[h][i][2]*inv,acc[h][i][3]*inv);
                if(LSE&&tx==0)LSE[static_cast<size_t>(bh)*NQ+r]=m[h][i]+log2f(l[h][i]);
            }
        }
}

// Strided Q read + direct BSHD O write for Idol Flash (0 ULP vs v3).
template<int Q_DTYPE, int OUT_DTYPE>
__attribute__((amdgpu_waves_per_eu(4,8)))
__launch_bounds__(256)
__global__ void rdna2_idol_flash_d64_v3_strided_fwd(
    const void* __restrict__ Q, size_t q_sb, size_t q_sh, size_t q_ss,
    const __half* __restrict__ K, const __half* __restrict__ V,
    void* __restrict__ O, size_t o_sb, size_t o_sh, size_t o_ss,
    int H, int NQ, int NK, float sm_scale_log2e) {
    constexpr int BM=128,BN=128,D=64;
    const int tid=threadIdx.x,ty=tid>>4,tx=tid&15;
    const int qs0=blockIdx.x*BM,bh=blockIdx.y;
    const size_t kb0=static_cast<size_t>(bh)*NK*D;
    const int qo=ty*4,ko=tx*8,vo=tx*4;
    const int lr=tid>>2,lc=(tid&3)*8;
    const int rp=tid>>3,vc=(tid&7)*8;
    __shared__ half2_t Qs[32][132];
    __shared__ half2_t KV[64*68];
    __shared__ half2_t P[64][66];
    {
        const int b = bh / H, hd = bh % H;
        const size_t q_bh = static_cast<size_t>(b) * q_sb + static_cast<size_t>(hd) * q_sh;
        #pragma unroll
        for(int h=0;h<2;++h) {
            const int r=h*64+lr,gr=qs0+r;
            #pragma unroll
            for(int j=0;j<8;++j) {
                if (gr < NQ) {
                    __half2 hv = idol_ld2_h2<Q_DTYPE>(Q, q_bh + static_cast<size_t>(gr)*q_ss + (lc+j)*2);
                    Qs[lc+j][r] = *reinterpret_cast<const half2_t*>(&hv);
                } else {
                    Qs[lc+j][r] = pack_h2(0,0);
                }
            }
        }
    }
    float m[2][4],l[2][4],acc[2][4][4];
    #pragma unroll
    for(int h=0;h<2;++h)
        #pragma unroll
        for(int i=0;i<4;++i) {
            m[h][i]=-INFINITY;l[h][i]=0;
            #pragma unroll
            for(int j=0;j<4;++j)acc[h][i][j]=0;
        }
    __syncthreads();
    for(int tile=0;tile<(NK+127)/128;++tile) {
        const int kstart=tile*BN;
        #pragma unroll
        for(int h=0;h<2;++h) {
            const int r=h*64+lr,gr=kstart+r;
            #pragma unroll
            for(int j=0;j<8;++j)
                KV[(lc+j)*132+r]=gr<NK?*reinterpret_cast<const half2_t*>(K+kb0+static_cast<size_t>(gr)*D+(lc+j)*2):pack_h2(0,0);
        }
        __syncthreads();
        float scores[2][4][8]={};
        #pragma nounroll
        for(int d=0;d<32;++d) {
            half2_t av[2][4],bv[8];
            #pragma unroll
            for(int h=0;h<2;++h)
                #pragma unroll
                for(int i=0;i<4;++i)av[h][i]=Qs[d][h*64+qo+i];
            #pragma unroll
            for(int j=0;j<8;++j)bv[j]=KV[d*132+ko+j];
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for(int h=0;h<2;++h)
                #pragma unroll
                for(int i=0;i<4;++i)
                    #pragma unroll
                    for(int j=0;j<8;++j)scores[h][i][j]=fdot2_f16(av[h][i],bv[j],scores[h][i][j]);
            __builtin_amdgcn_sched_barrier(0);
        }
        int4 vv0[2],vv1[2];
        #pragma unroll
        for(int p=0;p<2;++p) {
            const int r0=kstart+2*(rp+p*32),r1=r0+1;
            vv0[p]=r0<NK?*reinterpret_cast<const int4*>(V+kb0+static_cast<size_t>(r0)*D+vc):make_int4(0,0,0,0);
            vv1[p]=r1<NK?*reinterpret_cast<const int4*>(V+kb0+static_cast<size_t>(r1)*D+vc):make_int4(0,0,0,0);
        }
        #pragma unroll
        for(int h=0;h<2;++h) {
            #pragma unroll
            for(int i=0;i<4;++i) {
                float p[8],rm=-INFINITY;
                #pragma unroll
                for(int j=0;j<8;++j) {
                    p[j]=kstart+ko+j<NK?scores[h][i][j]*sm_scale_log2e:-INFINITY;
                    rm=fmaxf(rm,p[j]);
                }
                rm=fmaxf(rm,__shfl_xor(rm,8,16));rm=fmaxf(rm,__shfl_xor(rm,4,16));
                rm=fmaxf(rm,__shfl_xor(rm,2,16));rm=fmaxf(rm,__shfl_xor(rm,1,16));
                const float mn=fmaxf(m[h][i],rm),al=exp2f(m[h][i]-mn);
                #pragma unroll
                for(int j=0;j<8;++j)p[j]=exp2f(p[j]-mn);
                float sum=((p[0]+p[1])+(p[2]+p[3]))+((p[4]+p[5])+(p[6]+p[7]));
                sum+=__shfl_xor(sum,8,16);sum+=__shfl_xor(sum,4,16);
                sum+=__shfl_xor(sum,2,16);sum+=__shfl_xor(sum,1,16);
                l[h][i]=l[h][i]*al+sum;m[h][i]=mn;
                #pragma unroll
                for(int j=0;j<4;++j) {
                    acc[h][i][j]*=al;
                    P[qo+i][tx*4+j]=pack_h2(p[2*j],p[2*j+1]);
                }
            }
            __syncthreads();
            if(h==0) {
                #pragma unroll
                for(int p=0;p<2;++p) {
                    const __half* a=reinterpret_cast<const __half*>(&vv0[p]);
                    const __half* b=reinterpret_cast<const __half*>(&vv1[p]);
                    #pragma unroll
                    for(int j=0;j<8;++j) {
                        const __half2 v=__halves2half2(a[j],b[j]);
                        KV[(rp+p*32)*68+vc+j]=*reinterpret_cast<const half2_t*>(&v);
                    }
                }
                __syncthreads();
            }
            #pragma nounroll
            for(int k2=0;k2<64;++k2) {
                half2_t a[4],b[4];
                #pragma unroll
                for(int i=0;i<4;++i) {a[i]=P[qo+i][k2];b[i]=KV[k2*68+vo+i];}
                #pragma unroll
                for(int i=0;i<4;++i)
                    #pragma unroll
                    for(int j=0;j<4;++j)acc[h][i][j]=fdot2_f16(a[i],b[j],acc[h][i][j]);
            }
            __syncthreads();
        }
    }
    const int b = bh / H, hd = bh % H;
    const size_t o_bh = static_cast<size_t>(b) * o_sb + static_cast<size_t>(hd) * o_sh;
    #pragma unroll
    for(int h=0;h<2;++h)
        #pragma unroll
        for(int i=0;i<4;++i) {
            const int r=qs0+h*64+qo+i;
            if(r<NQ) {
                const float inv=1.0f/l[h][i];
                __half2 h01=__floats2half2_rn(acc[h][i][0]*inv,acc[h][i][1]*inv);
                __half2 h23=__floats2half2_rn(acc[h][i][2]*inv,acc[h][i][3]*inv);
                idol_st4_h2_pair<OUT_DTYPE>(O, o_bh + static_cast<size_t>(r)*o_ss + vo, h01, h23);
            }
        }
}

// Bounded scale: 2^85 <= FLT_MAX/(8*128*65536^2*log2(e)).
// Grid bounds: BH <= 65535 (HIP grid.y limit), NQ/NK <= 16777215 (HSA uint32_t grid_size_x with 256 threads).
static bool idol_valid(const void* Q,const void* K,const void* V,const void* O,
    int BH,int NQ,int NK,float scale) {
    return Q && K && V && O && ((reinterpret_cast<uintptr_t>(Q)|
        reinterpret_cast<uintptr_t>(K)|reinterpret_cast<uintptr_t>(V)|
        reinterpret_cast<uintptr_t>(O))&15)==0 && BH>0 && BH<=65535 && NQ>0 && NK>0 &&
        NQ<=16777215 && NK<=16777215 && isfinite(scale) && fabsf(scale)<=0x1p+85f;
}

static bool idol_stride_aligned(int dtype, size_t sb, size_t sh, size_t ss) {
    const size_t mult = (dtype == 0) ? 4u : 8u;
    return (sb % mult == 0) && (sh % mult == 0) && (ss % mult == 0);
}

extern "C" {

int rdna2_idol_sage_d64_v3_launch(
    const __half* Q, const __half* K, const __half* V,
    int8_t* Qq, int8_t* Kq, float* Qs, float* Ks,
    __half* O, int BH, int NQ, int NK, float sm_scale, hipStream_t stream
) {
    if (!idol_valid(Q,K,V,O,BH,NQ,NK,sm_scale) || !Qq || !Kq || !Qs || !Ks ||
        ((reinterpret_cast<uintptr_t>(Qq)|reinterpret_cast<uintptr_t>(Kq)|
          reinterpret_cast<uintptr_t>(Qs)|reinterpret_cast<uintptr_t>(Ks))&15)) return -1;
    int n_qblk64 = (NQ + 63) / 64;
    int n_kblk64 = (NK + 63) / 64;
    int n_qblk128 = (NQ + 127) / 128;
    float q_pre = sm_scale * 1.4426950408889634f;
    hipLaunchKernelGGL(rdna2_idol_quant_block64_d64_v3, dim3(n_qblk64, BH), dim3(256), 0, stream, Q, Qq, Qs, NQ, n_qblk64, q_pre, true);
    hipError_t e=hipGetLastError(); if(e!=hipSuccess) return static_cast<int>(e);
    hipLaunchKernelGGL(rdna2_idol_quant_block64_d64_v3, dim3(n_kblk64, BH), dim3(256), 0, stream, K, Kq, Ks, NK, n_kblk64, 1.0f, false);
    e=hipGetLastError(); if(e!=hipSuccess) return static_cast<int>(e);
    hipLaunchKernelGGL(rdna2_idol_sage_d64_v3_fwd, dim3(n_qblk128, BH), dim3(256), 0, stream, Qq, Kq, Q, V, Qs, Ks, O, NQ, NK, n_qblk64, n_kblk64);
    return static_cast<int>(hipGetLastError());
}

int rdna2_idol_flash_d64_v3_launch(
    const __half* Q, const __half* K, const __half* V,
    __half* O, float* LSE, int BH, int NQ, int NK, float sm_scale, hipStream_t stream
) {
    if (!idol_valid(Q,K,V,O,BH,NQ,NK,sm_scale) ||
        (LSE && (reinterpret_cast<uintptr_t>(LSE)&3))) return -1;
    int n_qblk128 = (NQ + 127) / 128;
    float sc_log2e = sm_scale * 1.4426950408889634f;
    hipLaunchKernelGGL(rdna2_idol_flash_d64_v3_fwd, dim3(n_qblk128, BH), dim3(256), 0, stream, Q, K, V, O, LSE, NQ, NK, sc_log2e);
    return static_cast<int>(hipGetLastError());
}

int rdna2_idol_sage_d64_v3_strided_launch(
    const void* Q, size_t q_sb, size_t q_sh, size_t q_ss,
    const void* K, size_t k_sb, size_t k_sh, size_t k_ss,
    const void* V, size_t v_sb, size_t v_sh, size_t v_ss, int v_already_hnd_f16,
    int8_t* Qq, int8_t* Kq, float* Qs, float* Ks, __half* V_scratch,
    void* O, size_t o_sb, size_t o_sh, size_t o_ss,
    int B, int H, int NQ, int NK, int io_dtype, float sm_scale, hipStream_t stream
) {
    if (B <= 0 || H <= 0 || B > 65535 / H || io_dtype < 0 || io_dtype > 2) return -1;
    const int BH = B * H;
    if (!idol_valid(Q, K, V, O, BH, NQ, NK, sm_scale) || !Qq || !Kq || !Qs || !Ks ||
        ((reinterpret_cast<uintptr_t>(Qq) | reinterpret_cast<uintptr_t>(Kq) |
          reinterpret_cast<uintptr_t>(Qs) | reinterpret_cast<uintptr_t>(Ks)) & 15)) return -1;
    if (!idol_stride_aligned(io_dtype, q_sb, q_sh, q_ss) ||
        !idol_stride_aligned(io_dtype, k_sb, k_sh, k_ss) ||
        !idol_stride_aligned(io_dtype, v_sb, v_sh, v_ss) ||
        !idol_stride_aligned(io_dtype, o_sb, o_sh, o_ss)) return -1;
    const __half* V_use = static_cast<const __half*>(V);
    if (!v_already_hnd_f16) {
        if (!V_scratch || (reinterpret_cast<uintptr_t>(V_scratch) & 15)) return -1;
        dim3 pgrid(NK, (H + 15) / 16, B);
        if (io_dtype == 0) hipLaunchKernelGGL((rdna2_idol_pack_d64_f16<0, false>), pgrid, dim3(256), 0, stream, V, v_sb, v_sh, v_ss, nullptr, 0, 0, 0, V_scratch, nullptr, H, NK);
        else if (io_dtype == 1) hipLaunchKernelGGL((rdna2_idol_pack_d64_f16<1, false>), pgrid, dim3(256), 0, stream, V, v_sb, v_sh, v_ss, nullptr, 0, 0, 0, V_scratch, nullptr, H, NK);
        else hipLaunchKernelGGL((rdna2_idol_pack_d64_f16<2, false>), pgrid, dim3(256), 0, stream, V, v_sb, v_sh, v_ss, nullptr, 0, 0, 0, V_scratch, nullptr, H, NK);
        hipError_t ep = hipGetLastError(); if (ep != hipSuccess) return static_cast<int>(ep);
        V_use = V_scratch;
    }
    const int n_qblk64 = (NQ + 63) / 64, n_kblk64 = (NK + 63) / 64, n_qblk128 = (NQ + 127) / 128;
    const float q_pre = sm_scale * 1.4426950408889634f;
    auto run_typed = [&](auto dt_tag) -> int {
        constexpr int DT = decltype(dt_tag)::value;
        hipLaunchKernelGGL((rdna2_idol_quant_block64_d64_v3_strided<DT>), dim3(n_qblk64, BH), dim3(256), 0, stream, Q, q_sb, q_sh, q_ss, H, Qq, Qs, NQ, n_qblk64, q_pre, true);
        hipError_t e = hipGetLastError(); if (e != hipSuccess) return static_cast<int>(e);
        hipLaunchKernelGGL((rdna2_idol_quant_block64_d64_v3_strided<DT>), dim3(n_kblk64, BH), dim3(256), 0, stream, K, k_sb, k_sh, k_ss, H, Kq, Ks, NK, n_kblk64, 1.0f, false);
        e = hipGetLastError(); if (e != hipSuccess) return static_cast<int>(e);
        hipLaunchKernelGGL((rdna2_idol_sage_d64_v3_strided_fwd<DT, DT>), dim3(n_qblk128, BH), dim3(256), 0, stream,
            Qq, Kq, Q, q_sb, q_sh, q_ss, V_use, Qs, Ks, O, o_sb, o_sh, o_ss, H, NQ, NK, n_qblk64, n_kblk64);
        return static_cast<int>(hipGetLastError());
    };
    if (io_dtype == 0) return run_typed(std::integral_constant<int, 0>{});
    if (io_dtype == 1) return run_typed(std::integral_constant<int, 1>{});
    return run_typed(std::integral_constant<int, 2>{});
}

int rdna2_idol_flash_d64_v3_strided_launch(
    const void* Q, size_t q_sb, size_t q_sh, size_t q_ss,
    const void* K, size_t k_sb, size_t k_sh, size_t k_ss,
    const void* V, size_t v_sb, size_t v_sh, size_t v_ss, int kv_already_hnd_f16,
    __half* K_scratch, __half* V_scratch,
    void* O, size_t o_sb, size_t o_sh, size_t o_ss,
    int B, int H, int NQ, int NK, int io_dtype, float sm_scale, hipStream_t stream
) {
    if (B <= 0 || H <= 0 || B > 65535 / H || (!kv_already_hnd_f16 && B > 32767) ||
        io_dtype < 0 || io_dtype > 2) return -1;
    const int BH = B * H;
    if (!idol_valid(Q, K, V, O, BH, NQ, NK, sm_scale)) return -1;
    if (!idol_stride_aligned(io_dtype, q_sb, q_sh, q_ss) ||
        !idol_stride_aligned(io_dtype, k_sb, k_sh, k_ss) ||
        !idol_stride_aligned(io_dtype, v_sb, v_sh, v_ss) ||
        !idol_stride_aligned(io_dtype, o_sb, o_sh, o_ss)) return -1;
    const __half* K_use = static_cast<const __half*>(K);
    const __half* V_use = static_cast<const __half*>(V);
    if (!kv_already_hnd_f16) {
        if (!K_scratch || !V_scratch ||
            ((reinterpret_cast<uintptr_t>(K_scratch) | reinterpret_cast<uintptr_t>(V_scratch)) & 15)) return -1;
        dim3 pgrid(NK, (H + 15) / 16, B * 2);
        if (io_dtype == 0) hipLaunchKernelGGL((rdna2_idol_pack_d64_f16<0, true>), pgrid, dim3(256), 0, stream, K, k_sb, k_sh, k_ss, V, v_sb, v_sh, v_ss, K_scratch, V_scratch, H, NK);
        else if (io_dtype == 1) hipLaunchKernelGGL((rdna2_idol_pack_d64_f16<1, true>), pgrid, dim3(256), 0, stream, K, k_sb, k_sh, k_ss, V, v_sb, v_sh, v_ss, K_scratch, V_scratch, H, NK);
        else hipLaunchKernelGGL((rdna2_idol_pack_d64_f16<2, true>), pgrid, dim3(256), 0, stream, K, k_sb, k_sh, k_ss, V, v_sb, v_sh, v_ss, K_scratch, V_scratch, H, NK);
        hipError_t ep = hipGetLastError(); if (ep != hipSuccess) return static_cast<int>(ep);
        K_use = K_scratch;
        V_use = V_scratch;
    }
    const int n_qblk128 = (NQ + 127) / 128;
    const float sc_log2e = sm_scale * 1.4426950408889634f;
    if (io_dtype == 0) hipLaunchKernelGGL((rdna2_idol_flash_d64_v3_strided_fwd<0, 0>), dim3(n_qblk128, BH), dim3(256), 0, stream, Q, q_sb, q_sh, q_ss, K_use, V_use, O, o_sb, o_sh, o_ss, H, NQ, NK, sc_log2e);
    else if (io_dtype == 1) hipLaunchKernelGGL((rdna2_idol_flash_d64_v3_strided_fwd<1, 1>), dim3(n_qblk128, BH), dim3(256), 0, stream, Q, q_sb, q_sh, q_ss, K_use, V_use, O, o_sb, o_sh, o_ss, H, NQ, NK, sc_log2e);
    else hipLaunchKernelGGL((rdna2_idol_flash_d64_v3_strided_fwd<2, 2>), dim3(n_qblk128, BH), dim3(256), 0, stream, Q, q_sb, q_sh, q_ss, K_use, V_use, O, o_sb, o_sh, o_ss, H, NQ, NK, sc_log2e);
    return static_cast<int>(hipGetLastError());
}

}
