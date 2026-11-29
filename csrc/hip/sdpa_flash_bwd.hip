// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

// ============================================================================
// Universal RDNA2 (gfx1030;gfx1031;gfx1032) Wave32 FlashAttention-2 Backward v2
//   - Compute: hardware v_dot2c_f32_f16 (FP16 inputs -> FP32 accumulation)
//   - Vectorized 128-bit (int4 / global_load_dwordx4) tile loads everywhere
//   - Deferred sm_scale epilogue multiplication (preserves +3.5 bits FP16 range in dS)
//   - Aliased B_s / DST_s LDS buffer eliminates dst[4][4] (16 VGPRs saved!)
//   - Zero atomics, 100% deterministic (split dKdV + dQ kernels)
//   - Target: 0 VGPR/SGPR spills, 0 scratch, <= 32 KiB LDS (2 WGs/CU!) across D=64 & D=128
//   - Layout: [B, H, N, D] contiguous FP16 (BHSD), BM=64, BN=64, 256 threads (8 waves/WG)
// ============================================================================

typedef __fp16 half2_t __attribute__((ext_vector_type(2)));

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

__device__ __forceinline__ half2_t zero_h2() {
    uint32_t z = 0u;
    return *reinterpret_cast<const half2_t*>(&z);
}

// Vectorized 128-bit loader: 256 threads load a [64 rows x 64 halfs] chunk into dst_s[32][68]
// Loads 1 int4 at a time (4 VGPRs peak instead of 8 VGPRs!) and computes lr/lc from tid to minimize live VGPRs.
__device__ __forceinline__ void load_chunk_64x64_transposed(
    half2_t (&dst_s)[32][68],
    const __half* __restrict__ base_ptr,
    int row_start, int max_rows, int D, int d_offset,
    int tid
) {
    const int lr = tid >> 2;
    const int lc = (tid & 3) * 8;
    const int gr = row_start + lr;
    if (gr < max_rows) {
        const int4* p4 = reinterpret_cast<const int4*>(
            base_ptr + static_cast<size_t>(gr) * D + d_offset + lc * 2
        );
        int4 v0 = p4[0];
        const half2_t* h0 = reinterpret_cast<const half2_t*>(&v0);
        dst_s[lc + 0][lr] = h0[0];
        dst_s[lc + 1][lr] = h0[1];
        dst_s[lc + 2][lr] = h0[2];
        dst_s[lc + 3][lr] = h0[3];
        __builtin_amdgcn_sched_barrier(0);
        int4 v1 = p4[1];
        const half2_t* h1 = reinterpret_cast<const half2_t*>(&v1);
        dst_s[lc + 4][lr] = h1[0];
        dst_s[lc + 5][lr] = h1[1];
        dst_s[lc + 6][lr] = h1[2];
        dst_s[lc + 7][lr] = h1[3];
    } else {
        half2_t z = zero_h2();
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst_s[lc + i][lr] = z;
    }
}

// Vectorized 128-bit loader packing row pairs (2*rp, 2*rp+1) into half2_t along row dim:
__device__ __forceinline__ void load_chunk_64x64_rowpaired(
    half2_t (&dst_s)[32][68],
    const __half* __restrict__ base_ptr,
    int row_start, int max_rows, int D, int d_offset,
    int tid
) {
    const int rp = tid >> 3;
    const int c8 = (tid & 7) * 8;
    const int r0 = row_start + 2 * rp;
    const int r1 = r0 + 1;
    int4 u0 = (r0 < max_rows)
        ? *reinterpret_cast<const int4*>(base_ptr + static_cast<size_t>(r0) * D + d_offset + c8)
        : make_int4(0, 0, 0, 0);
    int4 u1 = (r1 < max_rows)
        ? *reinterpret_cast<const int4*>(base_ptr + static_cast<size_t>(r1) * D + d_offset + c8)
        : make_int4(0, 0, 0, 0);
    const __half* h0 = reinterpret_cast<const __half*>(&u0);
    const __half* h1 = reinterpret_cast<const __half*>(&u1);
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        __half2 p2 = __halves2half2(h0[d], h1[d]);
        dst_s[rp][c8 + d] = *reinterpret_cast<const half2_t*>(&p2);
    }
}

// ============================================================================
// 0. Backward Preprocess: Delta[bh, i] = sum_d (O[bh, i, d] * dO[bh, i, d])
// ============================================================================
template <int D>
__launch_bounds__(256)
__global__ void fa2_bwd_preprocess_v2(
    const __half* __restrict__ O,
    const __half* __restrict__ dO,
    float* __restrict__ Delta,
    int NQ
) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + wave;
    const int bh = blockIdx.y;
    if (row >= NQ) return;

    const size_t off = (static_cast<size_t>(bh) * NQ + row) * D;
    const __half2* op  = reinterpret_cast<const __half2*>(O  + off);
    const __half2* dop = reinterpret_cast<const __half2*>(dO + off);

    float acc = 0.0f;
    constexpr int D2 = D / 2;
    #pragma unroll
    for (int i = lane; i < D2; i += 32) {
        float2 vo = __half22float2(op[i]);
        float2 vd = __half22float2(dop[i]);
        acc += vo.x * vd.x + vo.y * vd.y;
    }
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
        acc += __shfl_xor(acc, sh, 32);
    }
    if (lane == 0) {
        Delta[static_cast<size_t>(bh) * NQ + row] = acc;
    }
}

// ============================================================================
// 1. Forward (producing O + log2-base LSE for Backward)
//    LDS: D=64 -> 26,112 B (2 WGs/CU); D=128 -> 34,816 B (or 26,112 B if streaming Q)
//    Wait: keeping Q_s[D/2][68] for D=64 is 26.1 KiB; for D=128 let's test streaming Q?
//    No, Q is reused across all NK blocks, so Q_s[64][68] = 17.4 KiB -> total 34.8 KiB is faster
//    Wait: let's keep Q_s[D/2][68] (<= 34.8 KiB, well under 64 KiB LDS!)
// ============================================================================
template <int D, bool CAUSAL>
__launch_bounds__(256)
__global__ void fa2_fwd_lse_v2(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    __half* __restrict__ O,
    float* __restrict__ LSE,
    int NQ, int NK, float sm_scale_log2e
) {
    constexpr int BM = 64, BN = 64;
    constexpr int DC = D / 16;
    const int qblk = CAUSAL ? static_cast<int>((gridDim.y - 1u) - blockIdx.y) : static_cast<int>(blockIdx.x);
    const int bh   = CAUSAL ? static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;

    const int q_start = qblk * BM;
    const size_t q_base = static_cast<size_t>(bh) * NQ * D;
    const size_t k_base = static_cast<size_t>(bh) * NK * D;

    __shared__ half2_t Q_s[D / 2][68];
    __shared__ half2_t KV_s[32][68];
    __shared__ half2_t P_s[64][34];

    const int lr = tid >> 2;
    const int lc = (tid & 3) * 8;

    // Load full Q [64, D] with 128-bit int4 loads
    #pragma unroll
    for (int dh = 0; dh < D / 64; ++dh) {
        const int gr = q_start + lr;
        const int qh = dh * 32 + lc;
        if (gr < NQ) {
            const int4* qp4 = reinterpret_cast<const int4*>(
                Q + q_base + static_cast<size_t>(gr) * D + dh * 64 + lc * 2
            );
            int4 v0 = qp4[0], v1 = qp4[1];
            const half2_t* h0 = reinterpret_cast<const half2_t*>(&v0);
            const half2_t* h1 = reinterpret_cast<const half2_t*>(&v1);
            Q_s[qh + 0][lr] = h0[0]; Q_s[qh + 1][lr] = h0[1];
            Q_s[qh + 2][lr] = h0[2]; Q_s[qh + 3][lr] = h0[3];
            Q_s[qh + 4][lr] = h1[0]; Q_s[qh + 5][lr] = h1[1];
            Q_s[qh + 6][lr] = h1[2]; Q_s[qh + 7][lr] = h1[3];
        } else {
            half2_t z = zero_h2();
            #pragma unroll
            for (int i = 0; i < 8; ++i) Q_s[qh + i][lr] = z;
        }
    }

    float m_i[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_i[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4][DC];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < DC; ++j) acc[i][j] = 0.0f;

    const int q_off = ty * 4;
    const int k_off = tx * 4;

    int n_kblk = (NK + BN - 1) / BN;
    if constexpr (CAUSAL) {
        int max_k = min(NK, q_start + BM);
        n_kblk = (max_k + BN - 1) / BN;
    }

    __syncthreads();

    for (int kb = 0; kb < n_kblk; ++kb) {
        const int k_start = kb * BN;
        float s_f[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};

        #pragma unroll
        for (int dh = 0; dh < D / 64; ++dh) {
            load_chunk_64x64_transposed(KV_s, K + k_base, k_start, NK, D, dh * 64, tid);
            __syncthreads();

            const int qh_off = dh * 32;
            #pragma nounroll
            for (int kk = 0; kk < 32; ++kk) {
                half2_t q0=Q_s[qh_off+kk][q_off+0], q1=Q_s[qh_off+kk][q_off+1];
                half2_t q2=Q_s[qh_off+kk][q_off+2], q3=Q_s[qh_off+kk][q_off+3];
                half2_t k0=KV_s[kk][k_off+0], k1=KV_s[kk][k_off+1];
                half2_t k2=KV_s[kk][k_off+2], k3=KV_s[kk][k_off+3];
                __builtin_amdgcn_sched_barrier(0);
                s_f[0][0]=fdot2_f16(q0,k0,s_f[0][0]); s_f[0][1]=fdot2_f16(q0,k1,s_f[0][1]); s_f[0][2]=fdot2_f16(q0,k2,s_f[0][2]); s_f[0][3]=fdot2_f16(q0,k3,s_f[0][3]);
                s_f[1][0]=fdot2_f16(q1,k0,s_f[1][0]); s_f[1][1]=fdot2_f16(q1,k1,s_f[1][1]); s_f[1][2]=fdot2_f16(q1,k2,s_f[1][2]); s_f[1][3]=fdot2_f16(q1,k3,s_f[1][3]);
                s_f[2][0]=fdot2_f16(q2,k0,s_f[2][0]); s_f[2][1]=fdot2_f16(q2,k1,s_f[2][1]); s_f[2][2]=fdot2_f16(q2,k2,s_f[2][2]); s_f[2][3]=fdot2_f16(q2,k3,s_f[2][3]);
                s_f[3][0]=fdot2_f16(q3,k0,s_f[3][0]); s_f[3][1]=fdot2_f16(q3,k1,s_f[3][1]); s_f[3][2]=fdot2_f16(q3,k2,s_f[3][2]); s_f[3][3]=fdot2_f16(q3,k3,s_f[3][3]);
                __builtin_amdgcn_sched_barrier(0);
            }
            if constexpr (D > 64) {
                if (dh == 0) __syncthreads();
            }
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int qr = q_start + q_off + i;
            auto mask_ok = [&](int kc) -> bool {
                if (kc >= NK) return false;
                if constexpr (CAUSAL) return kc <= qr;
                return true;
            };
            float s0 = mask_ok(k_start+k_off+0) ? (s_f[i][0] * sm_scale_log2e) : -1e30f;
            float s1 = mask_ok(k_start+k_off+1) ? (s_f[i][1] * sm_scale_log2e) : -1e30f;
            float s2 = mask_ok(k_start+k_off+2) ? (s_f[i][2] * sm_scale_log2e) : -1e30f;
            float s3 = mask_ok(k_start+k_off+3) ? (s_f[i][3] * sm_scale_log2e) : -1e30f;

            float rm = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
            rm = fmaxf(rm, __shfl_xor(rm, 8, 16)); rm = fmaxf(rm, __shfl_xor(rm, 4, 16));
            rm = fmaxf(rm, __shfl_xor(rm, 2, 16)); rm = fmaxf(rm, __shfl_xor(rm, 1, 16));

            float mn = fmaxf(m_i[i], rm);
            float al = (m_i[i] <= -1e29f && mn <= -1e29f) ? 1.0f : exp2f(m_i[i] - mn);
            float p0 = (s0 <= -1e29f) ? 0.0f : exp2f(s0 - mn);
            float p1 = (s1 <= -1e29f) ? 0.0f : exp2f(s1 - mn);
            float p2 = (s2 <= -1e29f) ? 0.0f : exp2f(s2 - mn);
            float p3 = (s3 <= -1e29f) ? 0.0f : exp2f(s3 - mn);

            float rs = (p0 + p1) + (p2 + p3);
            rs += __shfl_xor(rs, 8, 16); rs += __shfl_xor(rs, 4, 16);
            rs += __shfl_xor(rs, 2, 16); rs += __shfl_xor(rs, 1, 16);

            l_i[i] = l_i[i] * al + rs;
            m_i[i] = mn;
            #pragma unroll
            for (int j = 0; j < DC; ++j) acc[i][j] *= al;

            P_s[q_off + i][tx * 2 + 0] = pack_h2(p0, p1);
            P_s[q_off + i][tx * 2 + 1] = pack_h2(p2, p3);
        }
        __syncthreads();

        #pragma unroll
        for (int dh = 0; dh < D / 64; ++dh) {
            load_chunk_64x64_rowpaired(KV_s, V + k_base, k_start, NK, D, dh * 64, tid);
            __syncthreads();

            const int ao = dh * 4;
            #pragma nounroll
            for (int k2 = 0; k2 < 32; ++k2) {
                half2_t p0=P_s[q_off+0][k2], p1=P_s[q_off+1][k2], p2=P_s[q_off+2][k2], p3=P_s[q_off+3][k2];
                half2_t w0=KV_s[k2][k_off+0], w1=KV_s[k2][k_off+1], w2=KV_s[k2][k_off+2], w3=KV_s[k2][k_off+3];
                __builtin_amdgcn_sched_barrier(0);
                acc[0][ao+0]=fdot2_f16(p0,w0,acc[0][ao+0]); acc[0][ao+1]=fdot2_f16(p0,w1,acc[0][ao+1]); acc[0][ao+2]=fdot2_f16(p0,w2,acc[0][ao+2]); acc[0][ao+3]=fdot2_f16(p0,w3,acc[0][ao+3]);
                acc[1][ao+0]=fdot2_f16(p1,w0,acc[1][ao+0]); acc[1][ao+1]=fdot2_f16(p1,w1,acc[1][ao+1]); acc[1][ao+2]=fdot2_f16(p1,w2,acc[1][ao+2]); acc[1][ao+3]=fdot2_f16(p1,w3,acc[1][ao+3]);
                acc[2][ao+0]=fdot2_f16(p2,w0,acc[2][ao+0]); acc[2][ao+1]=fdot2_f16(p2,w1,acc[2][ao+1]); acc[2][ao+2]=fdot2_f16(p2,w2,acc[2][ao+2]); acc[2][ao+3]=fdot2_f16(p2,w3,acc[2][ao+3]);
                acc[3][ao+0]=fdot2_f16(p3,w0,acc[3][ao+0]); acc[3][ao+1]=fdot2_f16(p3,w1,acc[3][ao+1]); acc[3][ao+2]=fdot2_f16(p3,w2,acc[3][ao+2]); acc[3][ao+3]=fdot2_f16(p3,w3,acc[3][ao+3]);
                __builtin_amdgcn_sched_barrier(0);
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int gr = q_start + q_off + i;
        if (gr >= NQ) continue;
        float inv_l = (l_i[i] > 0.0f) ? (1.0f / l_i[i]) : 0.0f;
        __half* o_row = O + q_base + static_cast<size_t>(gr) * D;
        #pragma unroll
        for (int dh = 0; dh < D / 64; ++dh) {
            int ao = dh * 4;
            int col = dh * 64 + k_off;
            *reinterpret_cast<__half2*>(o_row + col + 0) = __floats2half2_rn(acc[i][ao+0]*inv_l, acc[i][ao+1]*inv_l);
            *reinterpret_cast<__half2*>(o_row + col + 2) = __floats2half2_rn(acc[i][ao+2]*inv_l, acc[i][ao+3]*inv_l);
        }
        if (LSE != nullptr && tx == 0) {
            LSE[static_cast<size_t>(bh) * NQ + gr] = (l_i[i] > 0.0f) ? (m_i[i] + __log2f(l_i[i])) : 1e30f;
        }
    }
}

// ============================================================================
// 2. Backward Kernel B1: dK & dV (ZERO atomics, ZERO dst[4][4] VGPR array!)
//    Aliased union { B_s[32][68]; DST_s[64][34]; } saves 16 VGPRs at 0 extra LDS!
//    Sequential S^T -> P^T (stored to PT_s) -> dP^T -> dS^T (stored to DST_s)
//    saves ANOTHER 16 VGPRs for D=128 (so st[4][4] & dpt[4][4] never overlap!).
//    Wait: for D=64 we have plenty of VGPRs so we can keep FP32 P in regs,
//    while for D=128 let's template `SPLIT_ST_DPT` so we compare VGPRs & accuracy!
// ============================================================================
template <int D, bool CAUSAL, bool SPLIT_ST_DPT>
__attribute__((amdgpu_waves_per_eu((D == 64) ? 8 : 6, 8)))
__launch_bounds__(256)
__global__ void fa2_bwd_dkdv_v2(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    const __half* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ Delta,
    __half* __restrict__ dK,
    __half* __restrict__ dV,
    int NQ, int NK, float sm_scale
) {
    constexpr int BM = 64, BN = 64;
    constexpr int DC = D / 16;
    const float sm_scale_log2e = sm_scale * 1.4426950408889634f;

    const int kblk = CAUSAL ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.x);
    const int bh   = CAUSAL ? static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;

    const int k_start = kblk * BN;
    const size_t q_base = static_cast<size_t>(bh) * NQ * D;
    const size_t k_base = static_cast<size_t>(bh) * NK * D;

    // Total LDS = 8704 + 8704 + 8704 + 256 + 256 = 26,624 B (<= 32 KiB -> 2 WGs/CU!)
    __shared__ half2_t A_s[32][68];
    __shared__ union {
        half2_t B_s[32][68];
        half2_t DST_s[64][34];
    } bu;
    __shared__ half2_t PT_s[64][34];
    __shared__ float LSE_s[64];
    __shared__ float Del_s[64];

    float dk_acc[4][DC], dv_acc[4][DC];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < DC; ++j) {
            dk_acc[i][j] = 0.0f;
            dv_acc[i][j] = 0.0f;
        }

    const int k_off = ty * 4;
    const int q_off = tx * 4;

    int qblk_start = 0;
    if constexpr (CAUSAL) {
        qblk_start = k_start / BM;
    }
    const int n_qblk = (NQ + BM - 1) / BM;

    for (int qb = qblk_start; qb < n_qblk; ++qb) {
        const int q_start = qb * BM;

        if (tid < 64) {
            int gr = q_start + tid;
            LSE_s[tid] = (gr < NQ) ? LSE[static_cast<size_t>(bh) * NQ + gr] : 1e30f;
            Del_s[tid] = (gr < NQ) ? Delta[static_cast<size_t>(bh) * NQ + gr] : 0.0f;
        }

        if constexpr (SPLIT_ST_DPT) {
            // Pass 1A: Compute S^T = K @ Q^T, materialize P^T -> PT_s (frees st[4][4] before dpt[4][4]!)
            float st[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
            #pragma unroll
            for (int dh = 0; dh < D / 64; ++dh) {
                load_chunk_64x64_transposed(A_s, K + k_base, k_start, NK, D, dh * 64, tid);
                load_chunk_64x64_transposed(bu.B_s, Q + q_base, q_start, NQ, D, dh * 64, tid);
                __syncthreads();
                #pragma nounroll
                for (int kk = 0; kk < 32; ++kk) {
                    half2_t a0=A_s[kk][k_off+0], a1=A_s[kk][k_off+1], a2=A_s[kk][k_off+2], a3=A_s[kk][k_off+3];
                    half2_t b0=bu.B_s[kk][q_off+0], b1=bu.B_s[kk][q_off+1], b2=bu.B_s[kk][q_off+2], b3=bu.B_s[kk][q_off+3];
                    __builtin_amdgcn_sched_barrier(0);
                    st[0][0]=fdot2_f16(a0,b0,st[0][0]); st[0][1]=fdot2_f16(a0,b1,st[0][1]); st[0][2]=fdot2_f16(a0,b2,st[0][2]); st[0][3]=fdot2_f16(a0,b3,st[0][3]);
                    st[1][0]=fdot2_f16(a1,b0,st[1][0]); st[1][1]=fdot2_f16(a1,b1,st[1][1]); st[1][2]=fdot2_f16(a1,b2,st[1][2]); st[1][3]=fdot2_f16(a1,b3,st[1][3]);
                    st[2][0]=fdot2_f16(a2,b0,st[2][0]); st[2][1]=fdot2_f16(a2,b1,st[2][1]); st[2][2]=fdot2_f16(a2,b2,st[2][2]); st[2][3]=fdot2_f16(a2,b3,st[2][3]);
                    st[3][0]=fdot2_f16(a3,b0,st[3][0]); st[3][1]=fdot2_f16(a3,b1,st[3][1]); st[3][2]=fdot2_f16(a3,b2,st[3][2]); st[3][3]=fdot2_f16(a3,b3,st[3][3]);
                    __builtin_amdgcn_sched_barrier(0);
                }
                __syncthreads();
            }
            float lse0=LSE_s[q_off+0], lse1=LSE_s[q_off+1], lse2=LSE_s[q_off+2], lse3=LSE_s[q_off+3];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int kc = k_start + k_off + i;
                auto ok = [&](int qr) -> bool {
                    if (kc >= NK || qr >= NQ) return false;
                    if constexpr (CAUSAL) return kc <= qr;
                    return true;
                };
                float p0 = ok(q_start+q_off+0) ? exp2f(st[i][0] * sm_scale_log2e - lse0) : 0.0f;
                float p1 = ok(q_start+q_off+1) ? exp2f(st[i][1] * sm_scale_log2e - lse1) : 0.0f;
                float p2 = ok(q_start+q_off+2) ? exp2f(st[i][2] * sm_scale_log2e - lse2) : 0.0f;
                float p3 = ok(q_start+q_off+3) ? exp2f(st[i][3] * sm_scale_log2e - lse3) : 0.0f;
                PT_s[k_off + i][tx * 2 + 0] = pack_h2(p0, p1);
                PT_s[k_off + i][tx * 2 + 1] = pack_h2(p2, p3);
            }

            // Pass 1B: Compute dP^T = V @ dO^T (reuses same 16 VGPRs!)
            float dpt[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
            #pragma unroll
            for (int dh = 0; dh < D / 64; ++dh) {
                load_chunk_64x64_transposed(A_s, V + k_base, k_start, NK, D, dh * 64, tid);
                load_chunk_64x64_transposed(bu.B_s, dO + q_base, q_start, NQ, D, dh * 64, tid);
                __syncthreads();
                #pragma nounroll
                for (int kk = 0; kk < 32; ++kk) {
                    half2_t a0=A_s[kk][k_off+0], a1=A_s[kk][k_off+1], a2=A_s[kk][k_off+2], a3=A_s[kk][k_off+3];
                    half2_t b0=bu.B_s[kk][q_off+0], b1=bu.B_s[kk][q_off+1], b2=bu.B_s[kk][q_off+2], b3=bu.B_s[kk][q_off+3];
                    __builtin_amdgcn_sched_barrier(0);
                    dpt[0][0]=fdot2_f16(a0,b0,dpt[0][0]); dpt[0][1]=fdot2_f16(a0,b1,dpt[0][1]); dpt[0][2]=fdot2_f16(a0,b2,dpt[0][2]); dpt[0][3]=fdot2_f16(a0,b3,dpt[0][3]);
                    dpt[1][0]=fdot2_f16(a1,b0,dpt[1][0]); dpt[1][1]=fdot2_f16(a1,b1,dpt[1][1]); dpt[1][2]=fdot2_f16(a1,b2,dpt[1][2]); dpt[1][3]=fdot2_f16(a1,b3,dpt[1][3]);
                    dpt[2][0]=fdot2_f16(a2,b0,dpt[2][0]); dpt[2][1]=fdot2_f16(a2,b1,dpt[2][1]); dpt[2][2]=fdot2_f16(a2,b2,dpt[2][2]); dpt[2][3]=fdot2_f16(a2,b3,dpt[2][3]);
                    dpt[3][0]=fdot2_f16(a3,b0,dpt[3][0]); dpt[3][1]=fdot2_f16(a3,b1,dpt[3][1]); dpt[3][2]=fdot2_f16(a3,b2,dpt[3][2]); dpt[3][3]=fdot2_f16(a3,b3,dpt[3][3]);
                    __builtin_amdgcn_sched_barrier(0);
                }
                __syncthreads();
            }

            // Write unscaled dS^T = P^T * (dP^T - Delta) directly into aliased bu.DST_s!
            float del0=Del_s[q_off+0], del1=Del_s[q_off+1], del2=Del_s[q_off+2], del3=Del_s[q_off+3];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                half2_t ph01 = PT_s[k_off + i][tx * 2 + 0];
                half2_t ph23 = PT_s[k_off + i][tx * 2 + 1];
                float2 p01 = __half22float2(*reinterpret_cast<const __half2*>(&ph01));
                float2 p23 = __half22float2(*reinterpret_cast<const __half2*>(&ph23));
                bu.DST_s[k_off + i][tx * 2 + 0] = pack_h2(p01.x * (dpt[i][0] - del0), p01.y * (dpt[i][1] - del1));
                bu.DST_s[k_off + i][tx * 2 + 1] = pack_h2(p23.x * (dpt[i][2] - del2), p23.y * (dpt[i][3] - del3));
            }
            __syncthreads();
        } else {
            // Joint S^T & dP^T (keeps full FP32 P before forming unscaled dS^T -> bu.DST_s!)
            float st[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
            float dpt[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};

            #pragma unroll
            for (int dh = 0; dh < D / 64; ++dh) {
                load_chunk_64x64_transposed(A_s, K + k_base, k_start, NK, D, dh * 64, tid);
                load_chunk_64x64_transposed(bu.B_s, Q + q_base, q_start, NQ, D, dh * 64, tid);
                __syncthreads();
                #pragma nounroll
                for (int kk = 0; kk < 32; ++kk) {
                    half2_t a0=A_s[kk][k_off+0], a1=A_s[kk][k_off+1], a2=A_s[kk][k_off+2], a3=A_s[kk][k_off+3];
                    half2_t b0=bu.B_s[kk][q_off+0], b1=bu.B_s[kk][q_off+1], b2=bu.B_s[kk][q_off+2], b3=bu.B_s[kk][q_off+3];
                    __builtin_amdgcn_sched_barrier(0);
                    st[0][0]=fdot2_f16(a0,b0,st[0][0]); st[0][1]=fdot2_f16(a0,b1,st[0][1]); st[0][2]=fdot2_f16(a0,b2,st[0][2]); st[0][3]=fdot2_f16(a0,b3,st[0][3]);
                    st[1][0]=fdot2_f16(a1,b0,st[1][0]); st[1][1]=fdot2_f16(a1,b1,st[1][1]); st[1][2]=fdot2_f16(a1,b2,st[1][2]); st[1][3]=fdot2_f16(a1,b3,st[1][3]);
                    st[2][0]=fdot2_f16(a2,b0,st[2][0]); st[2][1]=fdot2_f16(a2,b1,st[2][1]); st[2][2]=fdot2_f16(a2,b2,st[2][2]); st[2][3]=fdot2_f16(a2,b3,st[2][3]);
                    st[3][0]=fdot2_f16(a3,b0,st[3][0]); st[3][1]=fdot2_f16(a3,b1,st[3][1]); st[3][2]=fdot2_f16(a3,b2,st[3][2]); st[3][3]=fdot2_f16(a3,b3,st[3][3]);
                    __builtin_amdgcn_sched_barrier(0);
                }
                __syncthreads();

                load_chunk_64x64_transposed(A_s, V + k_base, k_start, NK, D, dh * 64, tid);
                load_chunk_64x64_transposed(bu.B_s, dO + q_base, q_start, NQ, D, dh * 64, tid);
                __syncthreads();
                #pragma nounroll
                for (int kk = 0; kk < 32; ++kk) {
                    half2_t a0=A_s[kk][k_off+0], a1=A_s[kk][k_off+1], a2=A_s[kk][k_off+2], a3=A_s[kk][k_off+3];
                    half2_t b0=bu.B_s[kk][q_off+0], b1=bu.B_s[kk][q_off+1], b2=bu.B_s[kk][q_off+2], b3=bu.B_s[kk][q_off+3];
                    __builtin_amdgcn_sched_barrier(0);
                    dpt[0][0]=fdot2_f16(a0,b0,dpt[0][0]); dpt[0][1]=fdot2_f16(a0,b1,dpt[0][1]); dpt[0][2]=fdot2_f16(a0,b2,dpt[0][2]); dpt[0][3]=fdot2_f16(a0,b3,dpt[0][3]);
                    dpt[1][0]=fdot2_f16(a1,b0,dpt[1][0]); dpt[1][1]=fdot2_f16(a1,b1,dpt[1][1]); dpt[1][2]=fdot2_f16(a1,b2,dpt[1][2]); dpt[1][3]=fdot2_f16(a1,b3,dpt[1][3]);
                    dpt[2][0]=fdot2_f16(a2,b0,dpt[2][0]); dpt[2][1]=fdot2_f16(a2,b1,dpt[2][1]); dpt[2][2]=fdot2_f16(a2,b2,dpt[2][2]); dpt[2][3]=fdot2_f16(a2,b3,dpt[2][3]);
                    dpt[3][0]=fdot2_f16(a3,b0,dpt[3][0]); dpt[3][1]=fdot2_f16(a3,b1,dpt[3][1]); dpt[3][2]=fdot2_f16(a3,b2,dpt[3][2]); dpt[3][3]=fdot2_f16(a3,b3,dpt[3][3]);
                    __builtin_amdgcn_sched_barrier(0);
                }
                __syncthreads();
            }

            float lse0=LSE_s[q_off+0], lse1=LSE_s[q_off+1], lse2=LSE_s[q_off+2], lse3=LSE_s[q_off+3];
            float del0=Del_s[q_off+0], del1=Del_s[q_off+1], del2=Del_s[q_off+2], del3=Del_s[q_off+3];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int kc = k_start + k_off + i;
                auto ok = [&](int qr) -> bool {
                    if (kc >= NK || qr >= NQ) return false;
                    if constexpr (CAUSAL) return kc <= qr;
                    return true;
                };
                float p0 = ok(q_start+q_off+0) ? exp2f(st[i][0] * sm_scale_log2e - lse0) : 0.0f;
                float p1 = ok(q_start+q_off+1) ? exp2f(st[i][1] * sm_scale_log2e - lse1) : 0.0f;
                float p2 = ok(q_start+q_off+2) ? exp2f(st[i][2] * sm_scale_log2e - lse2) : 0.0f;
                float p3 = ok(q_start+q_off+3) ? exp2f(st[i][3] * sm_scale_log2e - lse3) : 0.0f;
                PT_s[k_off + i][tx * 2 + 0] = pack_h2(p0, p1);
                PT_s[k_off + i][tx * 2 + 1] = pack_h2(p2, p3);
                // Store unscaled dS^T directly into aliased bu.DST_s (ZERO dst[4][4] VGPRs!)
                bu.DST_s[k_off + i][tx * 2 + 0] = pack_h2(p0 * (dpt[i][0] - del0), p1 * (dpt[i][1] - del1));
                bu.DST_s[k_off + i][tx * 2 + 1] = pack_h2(p2 * (dpt[i][2] - del2), p3 * (dpt[i][3] - del3));
            }
            __syncthreads();
        }

        // 3. dV += P^T @ dO (reads PT_s + A_s; bu.DST_s stays untouched!)
        #pragma unroll
        for (int dh = 0; dh < D / 64; ++dh) {
            load_chunk_64x64_rowpaired(A_s, dO + q_base, q_start, NQ, D, dh * 64, tid);
            __syncthreads();

            const int ao = dh * 4;
            #pragma nounroll
            for (int k2 = 0; k2 < 32; ++k2) {
                half2_t p0=PT_s[k_off+0][k2], p1=PT_s[k_off+1][k2], p2=PT_s[k_off+2][k2], p3=PT_s[k_off+3][k2];
                half2_t w0=A_s[k2][q_off+0], w1=A_s[k2][q_off+1], w2=A_s[k2][q_off+2], w3=A_s[k2][q_off+3];
                __builtin_amdgcn_sched_barrier(0);
                dv_acc[0][ao+0]=fdot2_f16(p0,w0,dv_acc[0][ao+0]); dv_acc[0][ao+1]=fdot2_f16(p0,w1,dv_acc[0][ao+1]); dv_acc[0][ao+2]=fdot2_f16(p0,w2,dv_acc[0][ao+2]); dv_acc[0][ao+3]=fdot2_f16(p0,w3,dv_acc[0][ao+3]);
                dv_acc[1][ao+0]=fdot2_f16(p1,w0,dv_acc[1][ao+0]); dv_acc[1][ao+1]=fdot2_f16(p1,w1,dv_acc[1][ao+1]); dv_acc[1][ao+2]=fdot2_f16(p1,w2,dv_acc[1][ao+2]); dv_acc[1][ao+3]=fdot2_f16(p1,w3,dv_acc[1][ao+3]);
                dv_acc[2][ao+0]=fdot2_f16(p2,w0,dv_acc[2][ao+0]); dv_acc[2][ao+1]=fdot2_f16(p2,w1,dv_acc[2][ao+1]); dv_acc[2][ao+2]=fdot2_f16(p2,w2,dv_acc[2][ao+2]); dv_acc[2][ao+3]=fdot2_f16(p2,w3,dv_acc[2][ao+3]);
                dv_acc[3][ao+0]=fdot2_f16(p3,w0,dv_acc[3][ao+0]); dv_acc[3][ao+1]=fdot2_f16(p3,w1,dv_acc[3][ao+1]); dv_acc[3][ao+2]=fdot2_f16(p3,w2,dv_acc[3][ao+2]); dv_acc[3][ao+3]=fdot2_f16(p3,w3,dv_acc[3][ao+3]);
                __builtin_amdgcn_sched_barrier(0);
            }
            __syncthreads();
        }

        // 4. dK += dS_unscaled^T @ Q (reads bu.DST_s directly, saves 1 __syncthreads() + 16 VGPRs!)
        #pragma unroll
        for (int dh = 0; dh < D / 64; ++dh) {
            load_chunk_64x64_rowpaired(A_s, Q + q_base, q_start, NQ, D, dh * 64, tid);
            __syncthreads();

            const int ao = dh * 4;
            #pragma nounroll
            for (int k2 = 0; k2 < 32; ++k2) {
                half2_t p0=bu.DST_s[k_off+0][k2], p1=bu.DST_s[k_off+1][k2], p2=bu.DST_s[k_off+2][k2], p3=bu.DST_s[k_off+3][k2];
                half2_t w0=A_s[k2][q_off+0], w1=A_s[k2][q_off+1], w2=A_s[k2][q_off+2], w3=A_s[k2][q_off+3];
                __builtin_amdgcn_sched_barrier(0);
                dk_acc[0][ao+0]=fdot2_f16(p0,w0,dk_acc[0][ao+0]); dk_acc[0][ao+1]=fdot2_f16(p0,w1,dk_acc[0][ao+1]); dk_acc[0][ao+2]=fdot2_f16(p0,w2,dk_acc[0][ao+2]); dk_acc[0][ao+3]=fdot2_f16(p0,w3,dk_acc[0][ao+3]);
                dk_acc[1][ao+0]=fdot2_f16(p1,w0,dk_acc[1][ao+0]); dk_acc[1][ao+1]=fdot2_f16(p1,w1,dk_acc[1][ao+1]); dk_acc[1][ao+2]=fdot2_f16(p1,w2,dk_acc[1][ao+2]); dk_acc[1][ao+3]=fdot2_f16(p1,w3,dk_acc[1][ao+3]);
                dk_acc[2][ao+0]=fdot2_f16(p2,w0,dk_acc[2][ao+0]); dk_acc[2][ao+1]=fdot2_f16(p2,w1,dk_acc[2][ao+1]); dk_acc[2][ao+2]=fdot2_f16(p2,w2,dk_acc[2][ao+2]); dk_acc[2][ao+3]=fdot2_f16(p2,w3,dk_acc[2][ao+3]);
                dk_acc[3][ao+0]=fdot2_f16(p3,w0,dk_acc[3][ao+0]); dk_acc[3][ao+1]=fdot2_f16(p3,w1,dk_acc[3][ao+1]); dk_acc[3][ao+2]=fdot2_f16(p3,w2,dk_acc[3][ao+2]); dk_acc[3][ao+3]=fdot2_f16(p3,w3,dk_acc[3][ao+3]);
                __builtin_amdgcn_sched_barrier(0);
            }
            __syncthreads();
        }
    }

    // Epilogue: multiply deferred sm_scale onto dk_acc in FP32 before FP16 store!
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int gk = k_start + k_off + i;
        if (gk >= NK) continue;
        __half* dk_row = dK + k_base + static_cast<size_t>(gk) * D;
        __half* dv_row = dV + k_base + static_cast<size_t>(gk) * D;
        #pragma unroll
        for (int dh = 0; dh < D / 64; ++dh) {
            int ao = dh * 4;
            int col = dh * 64 + q_off;
            *reinterpret_cast<__half2*>(dk_row + col + 0) = __floats2half2_rn(dk_acc[i][ao+0] * sm_scale, dk_acc[i][ao+1] * sm_scale);
            *reinterpret_cast<__half2*>(dk_row + col + 2) = __floats2half2_rn(dk_acc[i][ao+2] * sm_scale, dk_acc[i][ao+3] * sm_scale);
            *reinterpret_cast<__half2*>(dv_row + col + 0) = __floats2half2_rn(dv_acc[i][ao+0], dv_acc[i][ao+1]);
            *reinterpret_cast<__half2*>(dv_row + col + 2) = __floats2half2_rn(dv_acc[i][ao+2], dv_acc[i][ao+3]);
        }
    }
}

// ============================================================================
// 3. Backward Kernel B2: dQ (ZERO atomics, 100% deterministic, deferred sm_scale!)
// ============================================================================
template <int D, bool CAUSAL>
__launch_bounds__(256)
__global__ void fa2_bwd_dq_v2(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    const __half* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ Delta,
    __half* __restrict__ dQ,
    int NQ, int NK, float sm_scale
) {
    constexpr int BM = 64, BN = 64;
    constexpr int DC = D / 16;
    const float sm_scale_log2e = sm_scale * 1.4426950408889634f;

    const int qblk = CAUSAL ? static_cast<int>((gridDim.y - 1u) - blockIdx.y) : static_cast<int>(blockIdx.x);
    const int bh   = CAUSAL ? static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;

    const int q_start = qblk * BM;
    const size_t q_base = static_cast<size_t>(bh) * NQ * D;
    const size_t k_base = static_cast<size_t>(bh) * NK * D;

    // Total LDS = 26,112 B (<= 32 KiB -> 2 WGs/CU!)
    __shared__ half2_t A_s[32][68];
    __shared__ half2_t B_s[32][68];
    __shared__ half2_t DS_s[64][34];

    const int q_off = ty * 4;
    const int k_off = tx * 4;

    float lse_r[4], del_r[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int gr = q_start + q_off + i;
        lse_r[i] = (gr < NQ) ? LSE[static_cast<size_t>(bh) * NQ + gr] : 1e30f;
        del_r[i] = (gr < NQ) ? Delta[static_cast<size_t>(bh) * NQ + gr] : 0.0f;
    }

    float dq_acc[4][DC];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < DC; ++j) dq_acc[i][j] = 0.0f;

    int n_kblk = (NK + BN - 1) / BN;
    if constexpr (CAUSAL) {
        int max_k = min(NK, q_start + BM);
        n_kblk = (max_k + BN - 1) / BN;
    }

    for (int kb = 0; kb < n_kblk; ++kb) {
        const int k_start = kb * BN;
        float s[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
        float dp[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};

        #pragma unroll
        for (int dh = 0; dh < D / 64; ++dh) {
            load_chunk_64x64_transposed(A_s, Q + q_base, q_start, NQ, D, dh * 64, tid);
            load_chunk_64x64_transposed(B_s, K + k_base, k_start, NK, D, dh * 64, tid);
            __syncthreads();
            #pragma nounroll
            for (int kk = 0; kk < 32; ++kk) {
                half2_t a0=A_s[kk][q_off+0], a1=A_s[kk][q_off+1], a2=A_s[kk][q_off+2], a3=A_s[kk][q_off+3];
                half2_t b0=B_s[kk][k_off+0], b1=B_s[kk][k_off+1], b2=B_s[kk][k_off+2], b3=B_s[kk][k_off+3];
                __builtin_amdgcn_sched_barrier(0);
                s[0][0]=fdot2_f16(a0,b0,s[0][0]); s[0][1]=fdot2_f16(a0,b1,s[0][1]); s[0][2]=fdot2_f16(a0,b2,s[0][2]); s[0][3]=fdot2_f16(a0,b3,s[0][3]);
                s[1][0]=fdot2_f16(a1,b0,s[1][0]); s[1][1]=fdot2_f16(a1,b1,s[1][1]); s[1][2]=fdot2_f16(a1,b2,s[1][2]); s[1][3]=fdot2_f16(a1,b3,s[1][3]);
                s[2][0]=fdot2_f16(a2,b0,s[2][0]); s[2][1]=fdot2_f16(a2,b1,s[2][1]); s[2][2]=fdot2_f16(a2,b2,s[2][2]); s[2][3]=fdot2_f16(a2,b3,s[2][3]);
                s[3][0]=fdot2_f16(a3,b0,s[3][0]); s[3][1]=fdot2_f16(a3,b1,s[3][1]); s[3][2]=fdot2_f16(a3,b2,s[3][2]); s[3][3]=fdot2_f16(a3,b3,s[3][3]);
                __builtin_amdgcn_sched_barrier(0);
            }
            __syncthreads();

            load_chunk_64x64_transposed(A_s, dO + q_base, q_start, NQ, D, dh * 64, tid);
            load_chunk_64x64_transposed(B_s, V + k_base, k_start, NK, D, dh * 64, tid);
            __syncthreads();
            #pragma nounroll
            for (int kk = 0; kk < 32; ++kk) {
                half2_t a0=A_s[kk][q_off+0], a1=A_s[kk][q_off+1], a2=A_s[kk][q_off+2], a3=A_s[kk][q_off+3];
                half2_t b0=B_s[kk][k_off+0], b1=B_s[kk][k_off+1], b2=B_s[kk][k_off+2], b3=B_s[kk][k_off+3];
                __builtin_amdgcn_sched_barrier(0);
                dp[0][0]=fdot2_f16(a0,b0,dp[0][0]); dp[0][1]=fdot2_f16(a0,b1,dp[0][1]); dp[0][2]=fdot2_f16(a0,b2,dp[0][2]); dp[0][3]=fdot2_f16(a0,b3,dp[0][3]);
                dp[1][0]=fdot2_f16(a1,b0,dp[1][0]); dp[1][1]=fdot2_f16(a1,b1,dp[1][1]); dp[1][2]=fdot2_f16(a1,b2,dp[1][2]); dp[1][3]=fdot2_f16(a1,b3,dp[1][3]);
                dp[2][0]=fdot2_f16(a2,b0,dp[2][0]); dp[2][1]=fdot2_f16(a2,b1,dp[2][1]); dp[2][2]=fdot2_f16(a2,b2,dp[2][2]); dp[2][3]=fdot2_f16(a2,b3,dp[2][3]);
                dp[3][0]=fdot2_f16(a3,b0,dp[3][0]); dp[3][1]=fdot2_f16(a3,b1,dp[3][1]); dp[3][2]=fdot2_f16(a3,b2,dp[3][2]); dp[3][3]=fdot2_f16(a3,b3,dp[3][3]);
                __builtin_amdgcn_sched_barrier(0);
            }
            __syncthreads();
        }

        // Compute unscaled dS = P * (dP - Delta) -> DS_s
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int qr = q_start + q_off + i;
            auto ok = [&](int kc) -> bool {
                if (qr >= NQ || kc >= NK) return false;
                if constexpr (CAUSAL) return kc <= qr;
                return true;
            };
            float p0 = ok(k_start+k_off+0) ? exp2f(s[i][0] * sm_scale_log2e - lse_r[i]) : 0.0f;
            float p1 = ok(k_start+k_off+1) ? exp2f(s[i][1] * sm_scale_log2e - lse_r[i]) : 0.0f;
            float p2 = ok(k_start+k_off+2) ? exp2f(s[i][2] * sm_scale_log2e - lse_r[i]) : 0.0f;
            float p3 = ok(k_start+k_off+3) ? exp2f(s[i][3] * sm_scale_log2e - lse_r[i]) : 0.0f;
            DS_s[q_off + i][tx * 2 + 0] = pack_h2(p0 * (dp[i][0] - del_r[i]), p1 * (dp[i][1] - del_r[i]));
            DS_s[q_off + i][tx * 2 + 1] = pack_h2(p2 * (dp[i][2] - del_r[i]), p3 * (dp[i][3] - del_r[i]));
        }
        __syncthreads();

        // dQ += dS_unscaled @ K
        #pragma unroll
        for (int dh = 0; dh < D / 64; ++dh) {
            load_chunk_64x64_rowpaired(A_s, K + k_base, k_start, NK, D, dh * 64, tid);
            __syncthreads();

            const int ao = dh * 4;
            #pragma nounroll
            for (int k2 = 0; k2 < 32; ++k2) {
                half2_t p0=DS_s[q_off+0][k2], p1=DS_s[q_off+1][k2], p2=DS_s[q_off+2][k2], p3=DS_s[q_off+3][k2];
                half2_t w0=A_s[k2][k_off+0], w1=A_s[k2][k_off+1], w2=A_s[k2][k_off+2], w3=A_s[k2][k_off+3];
                __builtin_amdgcn_sched_barrier(0);
                dq_acc[0][ao+0]=fdot2_f16(p0,w0,dq_acc[0][ao+0]); dq_acc[0][ao+1]=fdot2_f16(p0,w1,dq_acc[0][ao+1]); dq_acc[0][ao+2]=fdot2_f16(p0,w2,dq_acc[0][ao+2]); dq_acc[0][ao+3]=fdot2_f16(p0,w3,dq_acc[0][ao+3]);
                dq_acc[1][ao+0]=fdot2_f16(p1,w0,dq_acc[1][ao+0]); dq_acc[1][ao+1]=fdot2_f16(p1,w1,dq_acc[1][ao+1]); dq_acc[1][ao+2]=fdot2_f16(p1,w2,dq_acc[1][ao+2]); dq_acc[1][ao+3]=fdot2_f16(p1,w3,dq_acc[1][ao+3]);
                dq_acc[2][ao+0]=fdot2_f16(p2,w0,dq_acc[2][ao+0]); dq_acc[2][ao+1]=fdot2_f16(p2,w1,dq_acc[2][ao+1]); dq_acc[2][ao+2]=fdot2_f16(p2,w2,dq_acc[2][ao+2]); dq_acc[2][ao+3]=fdot2_f16(p2,w3,dq_acc[2][ao+3]);
                dq_acc[3][ao+0]=fdot2_f16(p3,w0,dq_acc[3][ao+0]); dq_acc[3][ao+1]=fdot2_f16(p3,w1,dq_acc[3][ao+1]); dq_acc[3][ao+2]=fdot2_f16(p3,w2,dq_acc[3][ao+2]); dq_acc[3][ao+3]=fdot2_f16(p3,w3,dq_acc[3][ao+3]);
                __builtin_amdgcn_sched_barrier(0);
            }
            __syncthreads();
        }
    }

    // Epilogue: deferred sm_scale multiplication in FP32
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int gr = q_start + q_off + i;
        if (gr >= NQ) continue;
        __half* dq_row = dQ + q_base + static_cast<size_t>(gr) * D;
        #pragma unroll
        for (int dh = 0; dh < D / 64; ++dh) {
            int ao = dh * 4;
            int col = dh * 64 + k_off;
            *reinterpret_cast<__half2*>(dq_row + col + 0) = __floats2half2_rn(dq_acc[i][ao+0] * sm_scale, dq_acc[i][ao+1] * sm_scale);
            *reinterpret_cast<__half2*>(dq_row + col + 2) = __floats2half2_rn(dq_acc[i][ao+2] * sm_scale, dq_acc[i][ao+3] * sm_scale);
        }
    }
}

extern "C" {

int fa2_v2_fwd(
    const __half* Q, const __half* K, const __half* V,
    __half* O, float* LSE,
    int BH, int NQ, int NK, int D, int causal, float sm_scale, hipStream_t stream
) {
    int n_qblk = (NQ + 63) / 64;
    if (causal && n_qblk > 65535) return -1;
    float sc_log2e = sm_scale * 1.4426950408889634f;
    if (D == 64 && !causal) hipLaunchKernelGGL((fa2_fwd_lse_v2<64, false>), dim3(n_qblk, BH), dim3(256), 0, stream, Q, K, V, O, LSE, NQ, NK, sc_log2e);
    else if (D == 64 && causal) hipLaunchKernelGGL((fa2_fwd_lse_v2<64, true>), dim3(BH, n_qblk), dim3(256), 0, stream, Q, K, V, O, LSE, NQ, NK, sc_log2e);
    else if (D == 128 && !causal) hipLaunchKernelGGL((fa2_fwd_lse_v2<128, false>), dim3(n_qblk, BH), dim3(256), 0, stream, Q, K, V, O, LSE, NQ, NK, sc_log2e);
    else if (D == 128 && causal) hipLaunchKernelGGL((fa2_fwd_lse_v2<128, true>), dim3(BH, n_qblk), dim3(256), 0, stream, Q, K, V, O, LSE, NQ, NK, sc_log2e);
    else return -1;
    return static_cast<int>(hipGetLastError());
}

// variant: 0 = joint ST/dPT (FP32 P), 1 = split ST->PT_s->dPT (lowest VGPRs for D=128!)
int fa2_v2_bwd(
    const __half* Q, const __half* K, const __half* V,
    const __half* O, const __half* dO, const float* LSE, float* Delta,
    __half* dQ, __half* dK, __half* dV,
    int BH, int NQ, int NK, int D, int causal, int split_st_dpt, float sm_scale, hipStream_t stream
) {
    int n_pre = (NQ + 7) / 8;
    int n_qblk = (NQ + 63) / 64;
    int n_kblk = (NK + 63) / 64;
    if (causal && (n_qblk > 65535 || n_kblk > 65535)) return -1;
    if (D == 64) {
        hipLaunchKernelGGL((fa2_bwd_preprocess_v2<64>), dim3(n_pre, BH), dim3(256), 0, stream, O, dO, Delta, NQ);
        if (!causal) {
            if (!split_st_dpt) hipLaunchKernelGGL((fa2_bwd_dkdv_v2<64, false, false>), dim3(n_kblk, BH), dim3(256), 0, stream, Q, K, V, dO, LSE, Delta, dK, dV, NQ, NK, sm_scale);
            else               hipLaunchKernelGGL((fa2_bwd_dkdv_v2<64, false, true>),  dim3(n_kblk, BH), dim3(256), 0, stream, Q, K, V, dO, LSE, Delta, dK, dV, NQ, NK, sm_scale);
            hipLaunchKernelGGL((fa2_bwd_dq_v2<64, false>), dim3(n_qblk, BH), dim3(256), 0, stream, Q, K, V, dO, LSE, Delta, dQ, NQ, NK, sm_scale);
        } else {
            if (!split_st_dpt) hipLaunchKernelGGL((fa2_bwd_dkdv_v2<64, true, false>), dim3(BH, n_kblk), dim3(256), 0, stream, Q, K, V, dO, LSE, Delta, dK, dV, NQ, NK, sm_scale);
            else               hipLaunchKernelGGL((fa2_bwd_dkdv_v2<64, true, true>),  dim3(BH, n_kblk), dim3(256), 0, stream, Q, K, V, dO, LSE, Delta, dK, dV, NQ, NK, sm_scale);
            hipLaunchKernelGGL((fa2_bwd_dq_v2<64, true>), dim3(BH, n_qblk), dim3(256), 0, stream, Q, K, V, dO, LSE, Delta, dQ, NQ, NK, sm_scale);
        }
    } else if (D == 128) {
        hipLaunchKernelGGL((fa2_bwd_preprocess_v2<128>), dim3(n_pre, BH), dim3(256), 0, stream, O, dO, Delta, NQ);
        if (!causal) {
            if (!split_st_dpt) hipLaunchKernelGGL((fa2_bwd_dkdv_v2<128, false, false>), dim3(n_kblk, BH), dim3(256), 0, stream, Q, K, V, dO, LSE, Delta, dK, dV, NQ, NK, sm_scale);
            else               hipLaunchKernelGGL((fa2_bwd_dkdv_v2<128, false, true>),  dim3(n_kblk, BH), dim3(256), 0, stream, Q, K, V, dO, LSE, Delta, dK, dV, NQ, NK, sm_scale);
            hipLaunchKernelGGL((fa2_bwd_dq_v2<128, false>), dim3(n_qblk, BH), dim3(256), 0, stream, Q, K, V, dO, LSE, Delta, dQ, NQ, NK, sm_scale);
        } else {
            if (!split_st_dpt) hipLaunchKernelGGL((fa2_bwd_dkdv_v2<128, true, false>), dim3(BH, n_kblk), dim3(256), 0, stream, Q, K, V, dO, LSE, Delta, dK, dV, NQ, NK, sm_scale);
            else               hipLaunchKernelGGL((fa2_bwd_dkdv_v2<128, true, true>),  dim3(BH, n_kblk), dim3(256), 0, stream, Q, K, V, dO, LSE, Delta, dK, dV, NQ, NK, sm_scale);
            hipLaunchKernelGGL((fa2_bwd_dq_v2<128, true>), dim3(BH, n_qblk), dim3(256), 0, stream, Q, K, V, dO, LSE, Delta, dQ, NQ, NK, sm_scale);
        }
    } else {
        return -1;
    }
    return static_cast<int>(hipGetLastError());
}

}

#include "sdpa_flash_bwd_v3.inc"
