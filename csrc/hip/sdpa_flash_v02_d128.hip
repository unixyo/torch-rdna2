// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// Clean-room v0.2 D128 exact Flash: BM128 BN128, 256 threads, 8x8 QK/PV.
// 64 KiB LDS; static 16-lane DPP broadcasts remove PV ds_bpermute waits.
// Online softmax uses DPP row_xmask reduction; hardware exp2 is validated
// against FP64 and deterministic. Optional masks use natural-unit maxima
// to preserve finite finfo.min/max additive-bias semantics.
// Selected by paired ABBA; see results/fwd_ablation_v02_dpp_exp.json.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>
#include <type_traits>
#include "sdpa_sequence_v03.h"

namespace {

typedef __fp16 fp16x2_v2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float fdot2_v2(uint32_t a, uint32_t b, float c) {
#if defined(__HIP_DEVICE_COMPILE__)
    fp16x2_v2 va = __builtin_bit_cast(fp16x2_v2, a);
    fp16x2_v2 vb = __builtin_bit_cast(fp16x2_v2, b);
    return __builtin_amdgcn_fdot2(va, vb, c, false);
#else
    (void)a; (void)b;
    return c;
#endif
}

__device__ __forceinline__ uint32_t pack_h2_f32_v2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return __builtin_bit_cast(uint32_t, h);
}

__device__ __forceinline__ float bf16_to_f32_v2(uint16_t b) {
    if ((b & 0x7fffu) > 0x7f80u) return __uint_as_float(0x7fc00000u);
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne_v2(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16);
}

template <int IO_DTYPE>
__device__ __forceinline__ uint4 ld8_as_h2x4_v2(const void* base, size_t off) {
    if constexpr (IO_DTYPE == 1) {
        return *reinterpret_cast<const uint4*>(static_cast<const __half*>(base) + off);
    } else if constexpr (IO_DTYPE == 2) {
        uint4 raw = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(base) + off);
        auto cvt = [](uint32_t w) -> uint32_t {
            float f0 = bf16_to_f32_v2(static_cast<uint16_t>(w & 0xffffu));
            float f1 = bf16_to_f32_v2(static_cast<uint16_t>(w >> 16));
            return pack_h2_f32_v2(f0, f1);
        };
        return make_uint4(cvt(raw.x), cvt(raw.y), cvt(raw.z), cvt(raw.w));
    } else {
        const float* fp = static_cast<const float*>(base) + off;
        float4 f0 = *reinterpret_cast<const float4*>(fp);
        float4 f1 = *reinterpret_cast<const float4*>(fp + 4);
        return make_uint4(
            pack_h2_f32_v2(f0.x, f0.y),
            pack_h2_f32_v2(f0.z, f0.w),
            pack_h2_f32_v2(f1.x, f1.y),
            pack_h2_f32_v2(f1.z, f1.w)
        );
    }
}

template <int IO_DTYPE>
__device__ __forceinline__ void st4_from_f32_v2(void* base, size_t off, float a, float b, float c, float d) {
    if constexpr (IO_DTYPE == 1) {
        uint2 out = make_uint2(pack_h2_f32_v2(a, b), pack_h2_f32_v2(c, d));
        *reinterpret_cast<uint2*>(static_cast<__half*>(base) + off) = out;
    } else if constexpr (IO_DTYPE == 2) {
        uint32_t w0 = static_cast<uint32_t>(f32_to_bf16_rne_v2(a)) |
                      (static_cast<uint32_t>(f32_to_bf16_rne_v2(b)) << 16);
        uint32_t w1 = static_cast<uint32_t>(f32_to_bf16_rne_v2(c)) |
                      (static_cast<uint32_t>(f32_to_bf16_rne_v2(d)) << 16);
        *reinterpret_cast<uint2*>(static_cast<uint16_t*>(base) + off) = make_uint2(w0, w1);
    } else {
        *reinterpret_cast<float4*>(static_cast<float*>(base) + off) = make_float4(a, b, c, d);
    }
}

__device__ __forceinline__ void pack_v_pair8(uint4 a, uint4 b, uint4& out_lo, uint4& out_hi) {
    out_lo.x = (a.x & 0x0000ffffu) | ((b.x & 0x0000ffffu) << 16);
    out_lo.y = (a.x >> 16)         | (b.x & 0xffff0000u);
    out_lo.z = (a.y & 0x0000ffffu) | ((b.y & 0x0000ffffu) << 16);
    out_lo.w = (a.y >> 16)         | (b.y & 0xffff0000u);
    out_hi.x = (a.z & 0x0000ffffu) | ((b.z & 0x0000ffffu) << 16);
    out_hi.y = (a.z >> 16)         | (b.z & 0xffff0000u);
    out_hi.z = (a.w & 0x0000ffffu) | ((b.w & 0x0000ffffu) << 16);
    out_hi.w = (a.w >> 16)         | (b.w & 0xffff0000u);
}

// XOR swizzle preserving 4-token (16-byte) contiguity for ds_read_b128!
// Because ((feat / PER) * 8) has lower 3 bits == 0, any 4-aligned token group
// [t0, t0+1, t0+2, t0+3] stays strictly contiguous in LDS for uint4 loads.
template <int F>
__device__ __forceinline__ int qk_swz(int feat, int tok) {
    constexpr int PER = F / 4; // 16 for D=128, 8 for D=64
    return feat * 128 + (tok ^ ((feat / PER) * 8));
}

template <int F>
__device__ __forceinline__ int q_swz128(int feat,int tok) {
    return feat*128+(tok ^ ((feat/(F/4))*8));
}

// V LDS swizzle: preserves 4-channel (16-byte) contiguity for uint4 reads/writes
// while rotating banks across token-pairs so cooperative stores have 0 conflicts.
template <int D>
__device__ __forceinline__ int v_swz(int pair, int d_col) {
    return pair * D + (d_col ^ ((pair & 3) * 8));
}

template<int CTRL> __device__ __forceinline__ uint32_t dpp_v02(uint32_t x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_mov_dpp(x,CTRL,0xf,0xf,false);
#else
    return x;
#endif
}

__device__ __forceinline__ float exp2_fast_v02(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    float y;
    asm("v_exp_f32 %0, %1" : "=v"(y) : "v"(x));
    return y;
#else
    return exp2f(x);
#endif
}

template <int D, int IO_DTYPE, bool CAUSAL, bool WRITE_LSE, bool HAS_MASK, bool PACKED = false, bool WINDOW = false>
__attribute__((amdgpu_waves_per_eu(4, 4)))
__launch_bounds__(256)
__global__ void rdna2_sdpa_v02_d128_kernel(
    const void* __restrict__ Q, size_t q_sb, size_t q_sh, size_t q_ss,
    const void* __restrict__ K, size_t k_sb, size_t k_sh, size_t k_ss,
    const void* __restrict__ V, size_t v_sb, size_t v_sh, size_t v_ss,
    void* __restrict__ O,       size_t o_sb, size_t o_sh, size_t o_ss,
    float* __restrict__ LSE,
    int Hq, int gqa_ratio, int NQ, int NK,
    float sm_scale_log2e,
    const void* __restrict__ Mask, int mask_dtype,
    size_t m_sb, size_t m_sh, size_t m_sq, size_t m_sk,
    Rdna2SequenceV03 seq
) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int F  = D / 2;   // 64 for D=128 (half2 count)
    constexpr int R  = 8;       // BM / 16 = 8 Q rows per thread
    constexpr int DC = D / 16;  // 8 for D=128 (O cols per thread)
    constexpr int DC4 = DC / 4; // 2 for D=128 (uint4 V reads per thread)

    __shared__ uint32_t qlds[F * BM];   // 32 KiB (D=128, BM=128)
    __shared__ uint32_t kvlds[F * BN];  // 32 KiB (D=128, BN=128) — aliased K then V

    const int q_blk = CAUSAL ? static_cast<int>((gridDim.z - 1u) - blockIdx.z) : static_cast<int>(blockIdx.x);
    const int hq    = CAUSAL ? static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.y);
    const int b     = CAUSAL ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.z);
    const int hk    = (gqa_ratio == 1) ? hq : (hq / gqa_ratio);
    int q0=0,k0=0;
    if constexpr (PACKED) {
        if (*seq.status != 0) return;
        q0=seq.cu_q[b]; k0=seq.cu_k[b];
        NQ=seq.cu_q[b+1]-q0; NK=seq.cu_k[b+1]-k0;
        if (q_blk*BM >= NQ) return;
    }

    const int tid = threadIdx.x;
    const int ty  = tid >> 4;   // 0..15 (Q group of 8 rows)
    const int tx  = tid & 15;   // 0..15 (K group of 8 cols / O col group)
    const int qo  = ty * 8;     // 0, 8, ..., 120 (8-aligned)
    const int ko  = tx * 8;     // 0, 8, ..., 120 (8-aligned)
    const int q_start = q_blk * BM;

    const size_t q_head = (PACKED ? static_cast<size_t>(q0) * q_ss : static_cast<size_t>(b) * q_sb) + static_cast<size_t>(hq) * q_sh;
    const size_t k_head = (PACKED ? static_cast<size_t>(k0) * k_ss : static_cast<size_t>(b) * k_sb) + static_cast<size_t>(hk) * k_sh;
    const size_t v_head = (PACKED ? static_cast<size_t>(k0) * v_ss : static_cast<size_t>(b) * v_sb) + static_cast<size_t>(hk) * v_sh;
    const size_t o_head = (PACKED ? static_cast<size_t>(q0) * o_ss : static_cast<size_t>(b) * o_sb) + static_cast<size_t>(hq) * o_sh;

    // 1. Cooperative 128-bit strided load of Q[q_start..q_start+127] -> qlds
    constexpr int T_PER_ROW = D / 8;            // 16 (D=128) or 8 (D=64)
    constexpr int ROWS_PER_IT = 256 / T_PER_ROW; // 16 (D=128) or 32 (D=64)
    const int ld_r0 = tid / T_PER_ROW;
    const int ld_c8 = (tid % T_PER_ROW) * 8;
    const int ld_f0 = ld_c8 >> 1;               // half2 feature offset (4-aligned)

    #pragma unroll
    for (int it = 0; it < BM / ROWS_PER_IT; ++it) {
        const int r = it * ROWS_PER_IT + ld_r0;
        const int gr = q_start + r;
        uint4 qv = (gr < NQ)
            ? ld8_as_h2x4_v2<IO_DTYPE>(Q, q_head + static_cast<size_t>(gr) * q_ss + ld_c8)
            : make_uint4(0u, 0u, 0u, 0u);
        qlds[q_swz128<F>(ld_f0 + 0, r)] = qv.x;
        qlds[q_swz128<F>(ld_f0 + 1, r)] = qv.y;
        qlds[q_swz128<F>(ld_f0 + 2, r)] = qv.z;
        qlds[q_swz128<F>(ld_f0 + 3, r)] = qv.w;
    }

    float m[R], l[R];
    float acc[R][DC];
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        m[i] = -INFINITY;
        l[i] = 0.0f;
        #pragma unroll
        for (int j = 0; j < DC; ++j) acc[i][j] = 0.0f;
    }

    int ntiles = (NK + BN - 1) / BN;
    if constexpr (CAUSAL) {
        ntiles = (min(NK, q_start + BM) + BN - 1) / BN;
    }

    int first_tile=0;
    if constexpr (WINDOW) {
        if(seq.left>=0) first_tile=max(0,q_start-seq.left)/BN;
        if(seq.right>=0) ntiles=min(ntiles,(min(NK,q_start+BM+seq.right)+BN-1)/BN);
    }
    for (int tile = first_tile; tile < ntiles; ++tile) {
        const int ks0 = tile * BN;

        // 2. Cooperative 128-bit strided load of K[ks0..ks0+127] -> kvlds
        #pragma unroll
        for (int it = 0; it < BN / ROWS_PER_IT; ++it) {
            const int r = it * ROWS_PER_IT + ld_r0;
            const int gn = ks0 + r;
            uint4 kv = (gn < NK)
                ? ld8_as_h2x4_v2<IO_DTYPE>(K, k_head + static_cast<size_t>(gn) * k_ss + ld_c8)
                : make_uint4(0u, 0u, 0u, 0u);
            kvlds[qk_swz<F>(ld_f0 + 0, r)] = kv.x;
            kvlds[qk_swz<F>(ld_f0 + 1, r)] = kv.y;
            kvlds[qk_swz<F>(ld_f0 + 2, r)] = kv.z;
            kvlds[qk_swz<F>(ld_f0 + 3, r)] = kv.w;
        }
        __syncthreads();

        // 3. QK^T: 4x4 outer product using 128-bit ds_read_b128 (2 LDS loads -> 16 fdot2!)
        float sf[R][8];
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            sf[i][0] = 0.0f; sf[i][1] = 0.0f; sf[i][2] = 0.0f; sf[i][3] = 0.0f; sf[i][4] = 0.0f; sf[i][5] = 0.0f; sf[i][6] = 0.0f; sf[i][7] = 0.0f;
        }

        #pragma nounroll
        for (int d = 0; d < F; ++d) {
            uint4 qa0 = *reinterpret_cast<const uint4*>(&qlds[q_swz128<F>(d,qo+0)]);
            uint4 qa1 = *reinterpret_cast<const uint4*>(&qlds[q_swz128<F>(d,qo+4)]);
            uint4 kb0 = *reinterpret_cast<const uint4*>(&kvlds[qk_swz<F>(d,ko+0)]);
            uint4 kb1 = *reinterpret_cast<const uint4*>(&kvlds[qk_swz<F>(d,ko+4)]);
            __builtin_amdgcn_sched_barrier(0);
            sf[0][0] = fdot2_v2(qa0.x,kb0.x,sf[0][0]);
            sf[0][1] = fdot2_v2(qa0.x,kb0.y,sf[0][1]);
            sf[0][2] = fdot2_v2(qa0.x,kb0.z,sf[0][2]);
            sf[0][3] = fdot2_v2(qa0.x,kb0.w,sf[0][3]);
            sf[0][4] = fdot2_v2(qa0.x,kb1.x,sf[0][4]);
            sf[0][5] = fdot2_v2(qa0.x,kb1.y,sf[0][5]);
            sf[0][6] = fdot2_v2(qa0.x,kb1.z,sf[0][6]);
            sf[0][7] = fdot2_v2(qa0.x,kb1.w,sf[0][7]);
            sf[1][0] = fdot2_v2(qa0.y,kb0.x,sf[1][0]);
            sf[1][1] = fdot2_v2(qa0.y,kb0.y,sf[1][1]);
            sf[1][2] = fdot2_v2(qa0.y,kb0.z,sf[1][2]);
            sf[1][3] = fdot2_v2(qa0.y,kb0.w,sf[1][3]);
            sf[1][4] = fdot2_v2(qa0.y,kb1.x,sf[1][4]);
            sf[1][5] = fdot2_v2(qa0.y,kb1.y,sf[1][5]);
            sf[1][6] = fdot2_v2(qa0.y,kb1.z,sf[1][6]);
            sf[1][7] = fdot2_v2(qa0.y,kb1.w,sf[1][7]);
            sf[2][0] = fdot2_v2(qa0.z,kb0.x,sf[2][0]);
            sf[2][1] = fdot2_v2(qa0.z,kb0.y,sf[2][1]);
            sf[2][2] = fdot2_v2(qa0.z,kb0.z,sf[2][2]);
            sf[2][3] = fdot2_v2(qa0.z,kb0.w,sf[2][3]);
            sf[2][4] = fdot2_v2(qa0.z,kb1.x,sf[2][4]);
            sf[2][5] = fdot2_v2(qa0.z,kb1.y,sf[2][5]);
            sf[2][6] = fdot2_v2(qa0.z,kb1.z,sf[2][6]);
            sf[2][7] = fdot2_v2(qa0.z,kb1.w,sf[2][7]);
            sf[3][0] = fdot2_v2(qa0.w,kb0.x,sf[3][0]);
            sf[3][1] = fdot2_v2(qa0.w,kb0.y,sf[3][1]);
            sf[3][2] = fdot2_v2(qa0.w,kb0.z,sf[3][2]);
            sf[3][3] = fdot2_v2(qa0.w,kb0.w,sf[3][3]);
            sf[3][4] = fdot2_v2(qa0.w,kb1.x,sf[3][4]);
            sf[3][5] = fdot2_v2(qa0.w,kb1.y,sf[3][5]);
            sf[3][6] = fdot2_v2(qa0.w,kb1.z,sf[3][6]);
            sf[3][7] = fdot2_v2(qa0.w,kb1.w,sf[3][7]);
            sf[4][0] = fdot2_v2(qa1.x,kb0.x,sf[4][0]);
            sf[4][1] = fdot2_v2(qa1.x,kb0.y,sf[4][1]);
            sf[4][2] = fdot2_v2(qa1.x,kb0.z,sf[4][2]);
            sf[4][3] = fdot2_v2(qa1.x,kb0.w,sf[4][3]);
            sf[4][4] = fdot2_v2(qa1.x,kb1.x,sf[4][4]);
            sf[4][5] = fdot2_v2(qa1.x,kb1.y,sf[4][5]);
            sf[4][6] = fdot2_v2(qa1.x,kb1.z,sf[4][6]);
            sf[4][7] = fdot2_v2(qa1.x,kb1.w,sf[4][7]);
            sf[5][0] = fdot2_v2(qa1.y,kb0.x,sf[5][0]);
            sf[5][1] = fdot2_v2(qa1.y,kb0.y,sf[5][1]);
            sf[5][2] = fdot2_v2(qa1.y,kb0.z,sf[5][2]);
            sf[5][3] = fdot2_v2(qa1.y,kb0.w,sf[5][3]);
            sf[5][4] = fdot2_v2(qa1.y,kb1.x,sf[5][4]);
            sf[5][5] = fdot2_v2(qa1.y,kb1.y,sf[5][5]);
            sf[5][6] = fdot2_v2(qa1.y,kb1.z,sf[5][6]);
            sf[5][7] = fdot2_v2(qa1.y,kb1.w,sf[5][7]);
            sf[6][0] = fdot2_v2(qa1.z,kb0.x,sf[6][0]);
            sf[6][1] = fdot2_v2(qa1.z,kb0.y,sf[6][1]);
            sf[6][2] = fdot2_v2(qa1.z,kb0.z,sf[6][2]);
            sf[6][3] = fdot2_v2(qa1.z,kb0.w,sf[6][3]);
            sf[6][4] = fdot2_v2(qa1.z,kb1.x,sf[6][4]);
            sf[6][5] = fdot2_v2(qa1.z,kb1.y,sf[6][5]);
            sf[6][6] = fdot2_v2(qa1.z,kb1.z,sf[6][6]);
            sf[6][7] = fdot2_v2(qa1.z,kb1.w,sf[6][7]);
            sf[7][0] = fdot2_v2(qa1.w,kb0.x,sf[7][0]);
            sf[7][1] = fdot2_v2(qa1.w,kb0.y,sf[7][1]);
            sf[7][2] = fdot2_v2(qa1.w,kb0.z,sf[7][2]);
            sf[7][3] = fdot2_v2(qa1.w,kb0.w,sf[7][3]);
            sf[7][4] = fdot2_v2(qa1.w,kb1.x,sf[7][4]);
            sf[7][5] = fdot2_v2(qa1.w,kb1.y,sf[7][5]);
            sf[7][6] = fdot2_v2(qa1.w,kb1.z,sf[7][6]);
            sf[7][7] = fdot2_v2(qa1.w,kb1.w,sf[7][7]);
            __builtin_amdgcn_sched_barrier(0);

        }

        // 4. Half-wave 16-lane online softmax with lazy O rescaling
        const bool need_tail = (ks0 + BN > NK);
        const bool need_causal = CAUSAL && (ks0 + BN > q_start);
        uint32_t pp0[R], pp1[R], pp2[R], pp3[R];
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            const int qr = q_start + qo + i;
            float p[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int kc = ks0 + ko + j;
                bool ok = true;
                if (need_tail) ok = (kc < NK);
                if (need_causal) ok = ok && (kc <= qr);
                if constexpr (WINDOW) ok = ok && rdna2_window_ok_v03(qr,kc,seq);
                float bias=0.0f;
                if constexpr(HAS_MASK) {
                    if(qr<NQ && kc<NK) {
                        const size_t mo=static_cast<size_t>(b)*m_sb+static_cast<size_t>(hq)*m_sh+
                                        static_cast<size_t>(qr)*m_sq+static_cast<size_t>(kc)*m_sk;
                        if(mask_dtype==0) ok=ok && static_cast<const uint8_t*>(Mask)[mo]!=0;
                        else if(mask_dtype==1) bias=static_cast<const float*>(Mask)[mo];
                        else if(mask_dtype==2) bias=__half2float(static_cast<const __half*>(Mask)[mo]);
                        else bias=bf16_to_f32_v2(static_cast<const uint16_t*>(Mask)[mo]);
                    }
                }
                const float score_scale=HAS_MASK?sm_scale_log2e*0.6931471805599453f:sm_scale_log2e;
                p[j]=ok?(sf[i][j]*score_scale+bias):-INFINITY;
            }
            float rm = fmaxf(fmaxf(fmaxf(p[0],p[1]),fmaxf(p[2],p[3])), fmaxf(fmaxf(p[4],p[5]),fmaxf(p[6],p[7])));
            rm = fmaxf(rm,__uint_as_float(dpp_v02<360>(__float_as_uint(rm))));
            rm = fmaxf(rm,__uint_as_float(dpp_v02<356>(__float_as_uint(rm))));
            rm = fmaxf(rm,__uint_as_float(dpp_v02<354>(__float_as_uint(rm))));
            rm = fmaxf(rm,__uint_as_float(dpp_v02<353>(__float_as_uint(rm))));
            const float mn = fmaxf(m[i], rm);
            if (mn > m[i] && l[i] > 0.0f) {
                const float al = exp2_fast_v02((m[i] - mn)*(HAS_MASK?1.4426950408889634f:1.0f));
                l[i] *= al;
                #pragma unroll
                for (int j = 0; j < DC; ++j) acc[i][j] *= al;
            }
            m[i] = mn;
            #pragma unroll
            for (int j = 0; j < 8; ++j) p[j] = (p[j] == -INFINITY) ? 0.0f : exp2_fast_v02((p[j] - mn)*(HAS_MASK?1.4426950408889634f:1.0f));
            float sum = ((p[0]+p[1])+(p[2]+p[3]))+((p[4]+p[5])+(p[6]+p[7]));
            sum += __uint_as_float(dpp_v02<360>(__float_as_uint(sum)));
            sum += __uint_as_float(dpp_v02<356>(__float_as_uint(sum)));
            sum += __uint_as_float(dpp_v02<354>(__float_as_uint(sum)));
            sum += __uint_as_float(dpp_v02<353>(__float_as_uint(sum)));
            l[i] += sum;
            pp0[i] = pack_h2_f32_v2(p[0], p[1]);
            pp1[i] = pack_h2_f32_v2(p[2], p[3]);
            pp2[i] = pack_h2_f32_v2(p[4], p[5]);
            pp3[i] = pack_h2_f32_v2(p[6], p[7]);
        }

        // 5. K is dead: alias kvlds with 128-bit strided V row-pairs (0 extra LDS!)
        __syncthreads();
        #pragma unroll
        for (int it = 0; it < 64 / ROWS_PER_IT; ++it) {
            const int rp = it * ROWS_PER_IT + ld_r0; // 0..31
            const int gn0 = ks0 + rp * 2;
            const int gn1 = gn0 + 1;
            uint4 va = (gn0 < NK)
                ? ld8_as_h2x4_v2<IO_DTYPE>(V, v_head + static_cast<size_t>(gn0) * v_ss + ld_c8)
                : make_uint4(0u, 0u, 0u, 0u);
            uint4 vb = (gn1 < NK)
                ? ld8_as_h2x4_v2<IO_DTYPE>(V, v_head + static_cast<size_t>(gn1) * v_ss + ld_c8)
                : make_uint4(0u, 0u, 0u, 0u);
            uint4 vlo, vhi;
            pack_v_pair8(va, vb, vlo, vhi);
            *reinterpret_cast<uint4*>(&kvlds[v_swz<D>(rp, ld_c8 + 0)]) = vlo;
            *reinterpret_cast<uint4*>(&kvlds[v_swz<D>(rp, ld_c8 + 4)]) = vhi;
        }
        __syncthreads();

        // 6. PV: 4xDC outer product using 128-bit ds_read_b128 (2 LDS loads -> 32 fdot2 for D=128!)
        { constexpr int pair=0;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int rp = pair * 4 + h;
                uint32_t pv[R];
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    pv[i] = dpp_v02<336>(h==0?pp0[i]:h==1?pp1[i]:h==2?pp2[i]:pp3[i]);
                }
                uint4 vv[DC4];
                #pragma unroll
                for (int g = 0; g < DC4; ++g) {
                    vv[g] = *reinterpret_cast<const uint4*>(&kvlds[v_swz<D>(rp, g * 64 + tx * 4)]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    #pragma unroll
                    for (int g = 0; g < DC4; ++g) {
                        acc[i][g * 4 + 0] = fdot2_v2(pv[i], vv[g].x, acc[i][g * 4 + 0]);
                        acc[i][g * 4 + 1] = fdot2_v2(pv[i], vv[g].y, acc[i][g * 4 + 1]);
                        acc[i][g * 4 + 2] = fdot2_v2(pv[i], vv[g].z, acc[i][g * 4 + 2]);
                        acc[i][g * 4 + 3] = fdot2_v2(pv[i], vv[g].w, acc[i][g * 4 + 3]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        { constexpr int pair=1;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int rp = pair * 4 + h;
                uint32_t pv[R];
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    pv[i] = dpp_v02<337>(h==0?pp0[i]:h==1?pp1[i]:h==2?pp2[i]:pp3[i]);
                }
                uint4 vv[DC4];
                #pragma unroll
                for (int g = 0; g < DC4; ++g) {
                    vv[g] = *reinterpret_cast<const uint4*>(&kvlds[v_swz<D>(rp, g * 64 + tx * 4)]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    #pragma unroll
                    for (int g = 0; g < DC4; ++g) {
                        acc[i][g * 4 + 0] = fdot2_v2(pv[i], vv[g].x, acc[i][g * 4 + 0]);
                        acc[i][g * 4 + 1] = fdot2_v2(pv[i], vv[g].y, acc[i][g * 4 + 1]);
                        acc[i][g * 4 + 2] = fdot2_v2(pv[i], vv[g].z, acc[i][g * 4 + 2]);
                        acc[i][g * 4 + 3] = fdot2_v2(pv[i], vv[g].w, acc[i][g * 4 + 3]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        { constexpr int pair=2;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int rp = pair * 4 + h;
                uint32_t pv[R];
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    pv[i] = dpp_v02<338>(h==0?pp0[i]:h==1?pp1[i]:h==2?pp2[i]:pp3[i]);
                }
                uint4 vv[DC4];
                #pragma unroll
                for (int g = 0; g < DC4; ++g) {
                    vv[g] = *reinterpret_cast<const uint4*>(&kvlds[v_swz<D>(rp, g * 64 + tx * 4)]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    #pragma unroll
                    for (int g = 0; g < DC4; ++g) {
                        acc[i][g * 4 + 0] = fdot2_v2(pv[i], vv[g].x, acc[i][g * 4 + 0]);
                        acc[i][g * 4 + 1] = fdot2_v2(pv[i], vv[g].y, acc[i][g * 4 + 1]);
                        acc[i][g * 4 + 2] = fdot2_v2(pv[i], vv[g].z, acc[i][g * 4 + 2]);
                        acc[i][g * 4 + 3] = fdot2_v2(pv[i], vv[g].w, acc[i][g * 4 + 3]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        { constexpr int pair=3;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int rp = pair * 4 + h;
                uint32_t pv[R];
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    pv[i] = dpp_v02<339>(h==0?pp0[i]:h==1?pp1[i]:h==2?pp2[i]:pp3[i]);
                }
                uint4 vv[DC4];
                #pragma unroll
                for (int g = 0; g < DC4; ++g) {
                    vv[g] = *reinterpret_cast<const uint4*>(&kvlds[v_swz<D>(rp, g * 64 + tx * 4)]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    #pragma unroll
                    for (int g = 0; g < DC4; ++g) {
                        acc[i][g * 4 + 0] = fdot2_v2(pv[i], vv[g].x, acc[i][g * 4 + 0]);
                        acc[i][g * 4 + 1] = fdot2_v2(pv[i], vv[g].y, acc[i][g * 4 + 1]);
                        acc[i][g * 4 + 2] = fdot2_v2(pv[i], vv[g].z, acc[i][g * 4 + 2]);
                        acc[i][g * 4 + 3] = fdot2_v2(pv[i], vv[g].w, acc[i][g * 4 + 3]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        { constexpr int pair=4;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int rp = pair * 4 + h;
                uint32_t pv[R];
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    pv[i] = dpp_v02<340>(h==0?pp0[i]:h==1?pp1[i]:h==2?pp2[i]:pp3[i]);
                }
                uint4 vv[DC4];
                #pragma unroll
                for (int g = 0; g < DC4; ++g) {
                    vv[g] = *reinterpret_cast<const uint4*>(&kvlds[v_swz<D>(rp, g * 64 + tx * 4)]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    #pragma unroll
                    for (int g = 0; g < DC4; ++g) {
                        acc[i][g * 4 + 0] = fdot2_v2(pv[i], vv[g].x, acc[i][g * 4 + 0]);
                        acc[i][g * 4 + 1] = fdot2_v2(pv[i], vv[g].y, acc[i][g * 4 + 1]);
                        acc[i][g * 4 + 2] = fdot2_v2(pv[i], vv[g].z, acc[i][g * 4 + 2]);
                        acc[i][g * 4 + 3] = fdot2_v2(pv[i], vv[g].w, acc[i][g * 4 + 3]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        { constexpr int pair=5;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int rp = pair * 4 + h;
                uint32_t pv[R];
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    pv[i] = dpp_v02<341>(h==0?pp0[i]:h==1?pp1[i]:h==2?pp2[i]:pp3[i]);
                }
                uint4 vv[DC4];
                #pragma unroll
                for (int g = 0; g < DC4; ++g) {
                    vv[g] = *reinterpret_cast<const uint4*>(&kvlds[v_swz<D>(rp, g * 64 + tx * 4)]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    #pragma unroll
                    for (int g = 0; g < DC4; ++g) {
                        acc[i][g * 4 + 0] = fdot2_v2(pv[i], vv[g].x, acc[i][g * 4 + 0]);
                        acc[i][g * 4 + 1] = fdot2_v2(pv[i], vv[g].y, acc[i][g * 4 + 1]);
                        acc[i][g * 4 + 2] = fdot2_v2(pv[i], vv[g].z, acc[i][g * 4 + 2]);
                        acc[i][g * 4 + 3] = fdot2_v2(pv[i], vv[g].w, acc[i][g * 4 + 3]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        { constexpr int pair=6;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int rp = pair * 4 + h;
                uint32_t pv[R];
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    pv[i] = dpp_v02<342>(h==0?pp0[i]:h==1?pp1[i]:h==2?pp2[i]:pp3[i]);
                }
                uint4 vv[DC4];
                #pragma unroll
                for (int g = 0; g < DC4; ++g) {
                    vv[g] = *reinterpret_cast<const uint4*>(&kvlds[v_swz<D>(rp, g * 64 + tx * 4)]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    #pragma unroll
                    for (int g = 0; g < DC4; ++g) {
                        acc[i][g * 4 + 0] = fdot2_v2(pv[i], vv[g].x, acc[i][g * 4 + 0]);
                        acc[i][g * 4 + 1] = fdot2_v2(pv[i], vv[g].y, acc[i][g * 4 + 1]);
                        acc[i][g * 4 + 2] = fdot2_v2(pv[i], vv[g].z, acc[i][g * 4 + 2]);
                        acc[i][g * 4 + 3] = fdot2_v2(pv[i], vv[g].w, acc[i][g * 4 + 3]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        { constexpr int pair=7;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int rp = pair * 4 + h;
                uint32_t pv[R];
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    pv[i] = dpp_v02<343>(h==0?pp0[i]:h==1?pp1[i]:h==2?pp2[i]:pp3[i]);
                }
                uint4 vv[DC4];
                #pragma unroll
                for (int g = 0; g < DC4; ++g) {
                    vv[g] = *reinterpret_cast<const uint4*>(&kvlds[v_swz<D>(rp, g * 64 + tx * 4)]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    #pragma unroll
                    for (int g = 0; g < DC4; ++g) {
                        acc[i][g * 4 + 0] = fdot2_v2(pv[i], vv[g].x, acc[i][g * 4 + 0]);
                        acc[i][g * 4 + 1] = fdot2_v2(pv[i], vv[g].y, acc[i][g * 4 + 1]);
                        acc[i][g * 4 + 2] = fdot2_v2(pv[i], vv[g].z, acc[i][g * 4 + 2]);
                        acc[i][g * 4 + 3] = fdot2_v2(pv[i], vv[g].w, acc[i][g * 4 + 3]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        { constexpr int pair=8;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int rp = pair * 4 + h;
                uint32_t pv[R];
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    pv[i] = dpp_v02<344>(h==0?pp0[i]:h==1?pp1[i]:h==2?pp2[i]:pp3[i]);
                }
                uint4 vv[DC4];
                #pragma unroll
                for (int g = 0; g < DC4; ++g) {
                    vv[g] = *reinterpret_cast<const uint4*>(&kvlds[v_swz<D>(rp, g * 64 + tx * 4)]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    #pragma unroll
                    for (int g = 0; g < DC4; ++g) {
                        acc[i][g * 4 + 0] = fdot2_v2(pv[i], vv[g].x, acc[i][g * 4 + 0]);
                        acc[i][g * 4 + 1] = fdot2_v2(pv[i], vv[g].y, acc[i][g * 4 + 1]);
                        acc[i][g * 4 + 2] = fdot2_v2(pv[i], vv[g].z, acc[i][g * 4 + 2]);
                        acc[i][g * 4 + 3] = fdot2_v2(pv[i], vv[g].w, acc[i][g * 4 + 3]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        { constexpr int pair=9;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int rp = pair * 4 + h;
                uint32_t pv[R];
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    pv[i] = dpp_v02<345>(h==0?pp0[i]:h==1?pp1[i]:h==2?pp2[i]:pp3[i]);
                }
                uint4 vv[DC4];
                #pragma unroll
                for (int g = 0; g < DC4; ++g) {
                    vv[g] = *reinterpret_cast<const uint4*>(&kvlds[v_swz<D>(rp, g * 64 + tx * 4)]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    #pragma unroll
                    for (int g = 0; g < DC4; ++g) {
                        acc[i][g * 4 + 0] = fdot2_v2(pv[i], vv[g].x, acc[i][g * 4 + 0]);
                        acc[i][g * 4 + 1] = fdot2_v2(pv[i], vv[g].y, acc[i][g * 4 + 1]);
                        acc[i][g * 4 + 2] = fdot2_v2(pv[i], vv[g].z, acc[i][g * 4 + 2]);
                        acc[i][g * 4 + 3] = fdot2_v2(pv[i], vv[g].w, acc[i][g * 4 + 3]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        { constexpr int pair=10;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int rp = pair * 4 + h;
                uint32_t pv[R];
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    pv[i] = dpp_v02<346>(h==0?pp0[i]:h==1?pp1[i]:h==2?pp2[i]:pp3[i]);
                }
                uint4 vv[DC4];
                #pragma unroll
                for (int g = 0; g < DC4; ++g) {
                    vv[g] = *reinterpret_cast<const uint4*>(&kvlds[v_swz<D>(rp, g * 64 + tx * 4)]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    #pragma unroll
                    for (int g = 0; g < DC4; ++g) {
                        acc[i][g * 4 + 0] = fdot2_v2(pv[i], vv[g].x, acc[i][g * 4 + 0]);
                        acc[i][g * 4 + 1] = fdot2_v2(pv[i], vv[g].y, acc[i][g * 4 + 1]);
                        acc[i][g * 4 + 2] = fdot2_v2(pv[i], vv[g].z, acc[i][g * 4 + 2]);
                        acc[i][g * 4 + 3] = fdot2_v2(pv[i], vv[g].w, acc[i][g * 4 + 3]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        { constexpr int pair=11;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int rp = pair * 4 + h;
                uint32_t pv[R];
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    pv[i] = dpp_v02<347>(h==0?pp0[i]:h==1?pp1[i]:h==2?pp2[i]:pp3[i]);
                }
                uint4 vv[DC4];
                #pragma unroll
                for (int g = 0; g < DC4; ++g) {
                    vv[g] = *reinterpret_cast<const uint4*>(&kvlds[v_swz<D>(rp, g * 64 + tx * 4)]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    #pragma unroll
                    for (int g = 0; g < DC4; ++g) {
                        acc[i][g * 4 + 0] = fdot2_v2(pv[i], vv[g].x, acc[i][g * 4 + 0]);
                        acc[i][g * 4 + 1] = fdot2_v2(pv[i], vv[g].y, acc[i][g * 4 + 1]);
                        acc[i][g * 4 + 2] = fdot2_v2(pv[i], vv[g].z, acc[i][g * 4 + 2]);
                        acc[i][g * 4 + 3] = fdot2_v2(pv[i], vv[g].w, acc[i][g * 4 + 3]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        { constexpr int pair=12;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int rp = pair * 4 + h;
                uint32_t pv[R];
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    pv[i] = dpp_v02<348>(h==0?pp0[i]:h==1?pp1[i]:h==2?pp2[i]:pp3[i]);
                }
                uint4 vv[DC4];
                #pragma unroll
                for (int g = 0; g < DC4; ++g) {
                    vv[g] = *reinterpret_cast<const uint4*>(&kvlds[v_swz<D>(rp, g * 64 + tx * 4)]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    #pragma unroll
                    for (int g = 0; g < DC4; ++g) {
                        acc[i][g * 4 + 0] = fdot2_v2(pv[i], vv[g].x, acc[i][g * 4 + 0]);
                        acc[i][g * 4 + 1] = fdot2_v2(pv[i], vv[g].y, acc[i][g * 4 + 1]);
                        acc[i][g * 4 + 2] = fdot2_v2(pv[i], vv[g].z, acc[i][g * 4 + 2]);
                        acc[i][g * 4 + 3] = fdot2_v2(pv[i], vv[g].w, acc[i][g * 4 + 3]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        { constexpr int pair=13;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int rp = pair * 4 + h;
                uint32_t pv[R];
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    pv[i] = dpp_v02<349>(h==0?pp0[i]:h==1?pp1[i]:h==2?pp2[i]:pp3[i]);
                }
                uint4 vv[DC4];
                #pragma unroll
                for (int g = 0; g < DC4; ++g) {
                    vv[g] = *reinterpret_cast<const uint4*>(&kvlds[v_swz<D>(rp, g * 64 + tx * 4)]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    #pragma unroll
                    for (int g = 0; g < DC4; ++g) {
                        acc[i][g * 4 + 0] = fdot2_v2(pv[i], vv[g].x, acc[i][g * 4 + 0]);
                        acc[i][g * 4 + 1] = fdot2_v2(pv[i], vv[g].y, acc[i][g * 4 + 1]);
                        acc[i][g * 4 + 2] = fdot2_v2(pv[i], vv[g].z, acc[i][g * 4 + 2]);
                        acc[i][g * 4 + 3] = fdot2_v2(pv[i], vv[g].w, acc[i][g * 4 + 3]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        { constexpr int pair=14;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int rp = pair * 4 + h;
                uint32_t pv[R];
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    pv[i] = dpp_v02<350>(h==0?pp0[i]:h==1?pp1[i]:h==2?pp2[i]:pp3[i]);
                }
                uint4 vv[DC4];
                #pragma unroll
                for (int g = 0; g < DC4; ++g) {
                    vv[g] = *reinterpret_cast<const uint4*>(&kvlds[v_swz<D>(rp, g * 64 + tx * 4)]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    #pragma unroll
                    for (int g = 0; g < DC4; ++g) {
                        acc[i][g * 4 + 0] = fdot2_v2(pv[i], vv[g].x, acc[i][g * 4 + 0]);
                        acc[i][g * 4 + 1] = fdot2_v2(pv[i], vv[g].y, acc[i][g * 4 + 1]);
                        acc[i][g * 4 + 2] = fdot2_v2(pv[i], vv[g].z, acc[i][g * 4 + 2]);
                        acc[i][g * 4 + 3] = fdot2_v2(pv[i], vv[g].w, acc[i][g * 4 + 3]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        { constexpr int pair=15;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int rp = pair * 4 + h;
                uint32_t pv[R];
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    pv[i] = dpp_v02<351>(h==0?pp0[i]:h==1?pp1[i]:h==2?pp2[i]:pp3[i]);
                }
                uint4 vv[DC4];
                #pragma unroll
                for (int g = 0; g < DC4; ++g) {
                    vv[g] = *reinterpret_cast<const uint4*>(&kvlds[v_swz<D>(rp, g * 64 + tx * 4)]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    #pragma unroll
                    for (int g = 0; g < DC4; ++g) {
                        acc[i][g * 4 + 0] = fdot2_v2(pv[i], vv[g].x, acc[i][g * 4 + 0]);
                        acc[i][g * 4 + 1] = fdot2_v2(pv[i], vv[g].y, acc[i][g * 4 + 1]);
                        acc[i][g * 4 + 2] = fdot2_v2(pv[i], vv[g].z, acc[i][g * 4 + 2]);
                        acc[i][g * 4 + 3] = fdot2_v2(pv[i], vv[g].w, acc[i][g * 4 + 3]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        __syncthreads();
    }

    // 7. Epilogue: direct strided O store + optional natural-log LSE
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        const int qr = q_start + qo + i;
        if (qr >= NQ) continue;
        const float inv_l = (l[i] > 0.0f) ? (1.0f / l[i]) : 0.0f;
        const size_t o_row = o_head + static_cast<size_t>(qr) * o_ss;
        #pragma unroll
        for (int g = 0; g < DC4; ++g) {
            const int col = g * 64 + tx * 4;
            st4_from_f32_v2<IO_DTYPE>(
                O, o_row + col,
                acc[i][g * 4 + 0] * inv_l,
                acc[i][g * 4 + 1] * inv_l,
                acc[i][g * 4 + 2] * inv_l,
                acc[i][g * 4 + 3] * inv_l
            );
        }
        if constexpr (WRITE_LSE) {
            if (tx == 0 && LSE != nullptr) {
                // Store log2-space LSE matching fa2_v2_bwd's exp2_fast_v02(s * log2e - lse) contract
                const float lse_log2 = (l[i] > 0.0f) ? (m[i]*(HAS_MASK?1.4426950408889634f:1.0f) + __log2f(l[i])) : 1.0e30f;
                LSE[PACKED ? static_cast<size_t>(hq)*seq.total_q+q0+qr : (static_cast<size_t>(b)*Hq+hq)*NQ+qr] = lse_log2;
            }
        }
    }
}

static bool sdpa_v2_aligned(int io_dtype, const void* ptr, size_t sb, size_t sh, size_t ss) {
    const size_t elem_bytes = (io_dtype == 0) ? 4u : 2u;
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    if ((p & 15u) != 0) return false;
    if ((sb * elem_bytes) % 16u != 0) return false;
    if ((sh * elem_bytes) % 16u != 0) return false;
    if ((ss * elem_bytes) % 16u != 0) return false;
    return true;
}

template <int D, int IO_DTYPE, bool HAS_MASK, bool PACKED = false, bool WINDOW = false>
static int launch_sdpa_v2_typed(
    const void* Q, size_t q_sb, size_t q_sh, size_t q_ss,
    const void* K, size_t k_sb, size_t k_sh, size_t k_ss,
    const void* V, size_t v_sb, size_t v_sh, size_t v_ss,
    void* O,       size_t o_sb, size_t o_sh, size_t o_ss,
    float* LSE,
    int B, int Hq, int gqa_ratio, int NQ, int NK,
    int causal, float sm_scale_log2e, hipStream_t stream,
    const void* Mask, int mask_dtype, size_t m_sb, size_t m_sh, size_t m_sq, size_t m_sk,
    Rdna2SequenceV03 seq = {}
) {
    const int n_qblk = (NQ + 127) / 128;
    const dim3 grid = causal ? dim3(Hq, B, n_qblk) : dim3(n_qblk, Hq, B);
    const bool wl = (LSE != nullptr);
    if (!causal && !wl) {
        hipLaunchKernelGGL((rdna2_sdpa_v02_d128_kernel<D, IO_DTYPE, false, false, HAS_MASK, PACKED, WINDOW>),
            grid, dim3(256), 0, stream, Q, q_sb, q_sh, q_ss, K, k_sb, k_sh, k_ss,
            V, v_sb, v_sh, v_ss, O, o_sb, o_sh, o_ss, LSE, Hq, gqa_ratio, NQ, NK, sm_scale_log2e, Mask,mask_dtype,m_sb,m_sh,m_sq,m_sk,seq);
    } else if (!causal && wl) {
        hipLaunchKernelGGL((rdna2_sdpa_v02_d128_kernel<D, IO_DTYPE, false, true, HAS_MASK, PACKED, WINDOW>),
            grid, dim3(256), 0, stream, Q, q_sb, q_sh, q_ss, K, k_sb, k_sh, k_ss,
            V, v_sb, v_sh, v_ss, O, o_sb, o_sh, o_ss, LSE, Hq, gqa_ratio, NQ, NK, sm_scale_log2e, Mask,mask_dtype,m_sb,m_sh,m_sq,m_sk,seq);
    } else if (causal && !wl) {
        hipLaunchKernelGGL((rdna2_sdpa_v02_d128_kernel<D, IO_DTYPE, true, false, HAS_MASK, PACKED, WINDOW>),
            grid, dim3(256), 0, stream, Q, q_sb, q_sh, q_ss, K, k_sb, k_sh, k_ss,
            V, v_sb, v_sh, v_ss, O, o_sb, o_sh, o_ss, LSE, Hq, gqa_ratio, NQ, NK, sm_scale_log2e, Mask,mask_dtype,m_sb,m_sh,m_sq,m_sk,seq);
    } else {
        hipLaunchKernelGGL((rdna2_sdpa_v02_d128_kernel<D, IO_DTYPE, true, true, HAS_MASK, PACKED, WINDOW>),
            grid, dim3(256), 0, stream, Q, q_sb, q_sh, q_ss, K, k_sb, k_sh, k_ss,
            V, v_sb, v_sh, v_ss, O, o_sb, o_sh, o_ss, LSE, Hq, gqa_ratio, NQ, NK, sm_scale_log2e, Mask,mask_dtype,m_sb,m_sh,m_sq,m_sk,seq);
    }
    return static_cast<int>(hipGetLastError());
}

} // namespace

extern "C" int rdna2_sdpa_v02_d128_fwd_launch(
    const void* Q, size_t q_sb, size_t q_sh, size_t q_ss,
    const void* K, size_t k_sb, size_t k_sh, size_t k_ss,
    const void* V, size_t v_sb, size_t v_sh, size_t v_ss,
    void* O,       size_t o_sb, size_t o_sh, size_t o_ss,
    float* LSE,
    int B, int Hq, int Hk, int NQ, int NK, int D,
    int io_dtype, int causal, float sm_scale, hipStream_t stream,
    const void* Mask, int mask_dtype, size_t m_sb, size_t m_sh, size_t m_sq, size_t m_sk
) {
    if (!Q || !K || !V || !O) return -1;
    if (B <= 0 || B > 65535 || Hq <= 0 || Hq > 65535 || Hk <= 0 || (Hq % Hk) != 0) return -1;
    if (NQ <= 0 || NK <= 0 || NQ > 16777215 || NK > 16777215) return -1;
    if (causal && ((NQ + 127) / 128) > 65535) return -1;
    if (D != 64 && D != 128) return -2;
    if (io_dtype < 0 || io_dtype > 2) return -2;
    if (!isfinite(sm_scale) || fabsf(sm_scale) > 1.0e25f) return -1;
    if (!sdpa_v2_aligned(io_dtype, Q, q_sb, q_sh, q_ss) ||
        !sdpa_v2_aligned(io_dtype, K, k_sb, k_sh, k_ss) ||
        !sdpa_v2_aligned(io_dtype, V, v_sb, v_sh, v_ss) ||
        !sdpa_v2_aligned(io_dtype, O, o_sb, o_sh, o_ss)) {
        return -4;
    }
    const int gqa_ratio = Hq / Hk;
    const float sm_scale_log2e = sm_scale * 1.4426950408889634f;
    if (D != 128) return -2;
    if (Mask) {
        if (mask_dtype < 0 || mask_dtype > 3) return -1;
        if (io_dtype == 1) return launch_sdpa_v2_typed<128,1,true>(Q,q_sb,q_sh,q_ss,K,k_sb,k_sh,k_ss,V,v_sb,v_sh,v_ss,O,o_sb,o_sh,o_ss,LSE,B,Hq,gqa_ratio,NQ,NK,causal,sm_scale_log2e,stream,Mask,mask_dtype,m_sb,m_sh,m_sq,m_sk);
        if (io_dtype == 2) return launch_sdpa_v2_typed<128,2,true>(Q,q_sb,q_sh,q_ss,K,k_sb,k_sh,k_ss,V,v_sb,v_sh,v_ss,O,o_sb,o_sh,o_ss,LSE,B,Hq,gqa_ratio,NQ,NK,causal,sm_scale_log2e,stream,Mask,mask_dtype,m_sb,m_sh,m_sq,m_sk);
        return launch_sdpa_v2_typed<128,0,true>(Q,q_sb,q_sh,q_ss,K,k_sb,k_sh,k_ss,V,v_sb,v_sh,v_ss,O,o_sb,o_sh,o_ss,LSE,B,Hq,gqa_ratio,NQ,NK,causal,sm_scale_log2e,stream,Mask,mask_dtype,m_sb,m_sh,m_sq,m_sk);
    }
    if (io_dtype == 1) return launch_sdpa_v2_typed<128,1,false>(Q,q_sb,q_sh,q_ss,K,k_sb,k_sh,k_ss,V,v_sb,v_sh,v_ss,O,o_sb,o_sh,o_ss,LSE,B,Hq,gqa_ratio,NQ,NK,causal,sm_scale_log2e,stream,Mask,mask_dtype,m_sb,m_sh,m_sq,m_sk);
    if (io_dtype == 2) return launch_sdpa_v2_typed<128,2,false>(Q,q_sb,q_sh,q_ss,K,k_sb,k_sh,k_ss,V,v_sb,v_sh,v_ss,O,o_sb,o_sh,o_ss,LSE,B,Hq,gqa_ratio,NQ,NK,causal,sm_scale_log2e,stream,Mask,mask_dtype,m_sb,m_sh,m_sq,m_sk);
    return launch_sdpa_v2_typed<128,0,false>(Q,q_sb,q_sh,q_ss,K,k_sb,k_sh,k_ss,V,v_sb,v_sh,v_ss,O,o_sb,o_sh,o_ss,LSE,B,Hq,gqa_ratio,NQ,NK,causal,sm_scale_log2e,stream,Mask,mask_dtype,m_sb,m_sh,m_sq,m_sk);
}

extern "C" int rdna2_sdpa_v03_d128_fwd_launch(
    const void* Q,size_t q_sb,size_t q_sh,size_t q_ss,
    const void* K,size_t k_sb,size_t k_sh,size_t k_ss,
    const void* V,size_t v_sb,size_t v_sh,size_t v_ss,
    void* O,size_t o_sb,size_t o_sh,size_t o_ss,float* LSE,
    int B,int Hq,int Hk,int NQ,int NK,int D,int io_dtype,int causal,float sm_scale,void* stream,
    const int32_t* cu_q,const int32_t* cu_k,int32_t* status,
    int total_q,int total_k,int window_left,int window_right) {
    const bool packed=cu_q!=nullptr || cu_k!=nullptr;
    if(!packed && (!Q||!K||!V||!O)) return -1;
    if(packed && ((total_q>0&&(!Q||!O))||(total_k>0&&(!K||!V)))) return -1;
    if(B<=0||B>65535||Hq<=0||Hq>65535||Hk<=0||Hq%Hk) return -2;
    if(NQ<0||NK<0||NQ>16777215||NK>16777215) return -3;
    if(io_dtype<0||io_dtype>2||!isfinite(sm_scale)||fabsf(sm_scale)>1.0e25f) return -4;
    if(window_left< -1||window_right< -1||window_left>16777215||window_right>16777215) return -5;
    if(packed && (!cu_q||!cu_k||!status||total_q<0||total_k<0||total_q>16777215||total_k>16777215)) return -6;
    if(!sdpa_v2_aligned(io_dtype,Q,q_sb,q_sh,q_ss)||!sdpa_v2_aligned(io_dtype,K,k_sb,k_sh,k_ss)||
       !sdpa_v2_aligned(io_dtype,V,v_sb,v_sh,v_ss)||!sdpa_v2_aligned(io_dtype,O,o_sb,o_sh,o_ss)) return -7;
    if(D!=128) return -8;
    if(NQ==0) return 0;
    if(causal && (NQ+127)/128>65535) return -9;
    const int gqa_ratio=Hq/Hk;
    const float sm_scale_log2e=sm_scale*1.4426950408889634f;
    hipStream_t st=static_cast<hipStream_t>(stream);
    Rdna2SequenceV03 seq{cu_q,cu_k,status,total_q,total_k,window_left,window_right};
    const bool window=window_left>=0 || window_right>=0;
    #define R3_TYPED(DIM,IO,P,W) launch_sdpa_v2_typed<DIM,IO,false,P,W>(Q,q_sb,q_sh,q_ss,K,k_sb,k_sh,k_ss,V,v_sb,v_sh,v_ss,O,o_sb,o_sh,o_ss,LSE,B,Hq,gqa_ratio,NQ,NK,causal,sm_scale_log2e,st,nullptr,0,0,0,0,0,seq)
    #define R3_IO(DIM,P,W) do { if(io_dtype==0) return R3_TYPED(DIM,0,P,W); if(io_dtype==1) return R3_TYPED(DIM,1,P,W); return R3_TYPED(DIM,2,P,W); } while(0)
    if(packed) {if(window){R3_IO(128,true,true);}R3_IO(128,true,false);}
    if(window){R3_IO(128,false,true);}R3_IO(128,false,false);
    #undef R3_IO
    #undef R3_TYPED
}
