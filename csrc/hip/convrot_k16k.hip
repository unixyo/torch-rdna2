// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
//
// Generalized Wave32 ConvRot256 (H4^4 Radix-4 Hadamard) + Activation + Rowwise INT8 Quantization.
// Upgrades over diffusion-v4:
//   1. Native FP32 (0), FP16 (1), and BF16 (2) input loads (zero FP32 upcast scratch!).
//   2. Lifts K limit from <= 12288 to UNLIMITED (K <= 15360 1-pass, K > 15360 4 KiB LDS 2-pass),
//      directly unlocking MiniMax H3 DiT mlp.fc2 (K=14336) and K=16384+ layers!
//   3. Preserves NaN propagation and exact RNE INT8 quantization contract.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>
#include <type_traits>

namespace {

__device__ __forceinline__ float bf16_to_f32_cr(uint16_t b) {
    if ((b & 0x7fffu) > 0x7f80u) return __uint_as_float(0x7fc00000u);
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

template <int IN_DTYPE>
__device__ __forceinline__ float4 load_f4_typed(const void* row_base, int idx) {
    if constexpr (IN_DTYPE == 0) {
        return *reinterpret_cast<const float4*>(static_cast<const float*>(row_base) + idx);
    } else if constexpr (IN_DTYPE == 1) {
        uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const __half*>(row_base) + idx);
        __half2 h0 = __builtin_bit_cast(__half2, raw.x);
        __half2 h1 = __builtin_bit_cast(__half2, raw.y);
        float2 f0 = __half22float2(h0);
        float2 f1 = __half22float2(h1);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    } else {
        uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(row_base) + idx);
        return make_float4(
            bf16_to_f32_cr(static_cast<uint16_t>(raw.x & 0xffffu)),
            bf16_to_f32_cr(static_cast<uint16_t>(raw.x >> 16)),
            bf16_to_f32_cr(static_cast<uint16_t>(raw.y & 0xffffu)),
            bf16_to_f32_cr(static_cast<uint16_t>(raw.y >> 16))
        );
    }
}

__device__ __forceinline__ float silu_cr(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float situ_cr(float hidden, float gate) {
    const float gated = (tanhf(gate * 0.25f) * 4.0f) *
                        (1.0f / (1.0f + expf(-gate)));
    return (tanhf(hidden * 0.04f) * 25.0f) * gated;
}

__device__ __forceinline__ float gelu_tanh_cr(float v) {
    constexpr float c = 0.7978845608028654f;
    return 0.5f * v * (1.0f + tanhf(c * (v + 0.044715f * v * v * v)));
}

template <int IN_DTYPE, int ACT_MODE>
__device__ __forceinline__ float4 load_and_act_typed(const void* row_base, int K, int idx) {
    if constexpr (ACT_MODE == 0) {
        return load_f4_typed<IN_DTYPE>(row_base, idx);
    } else if constexpr (ACT_MODE == 1) {
        float4 fg = load_f4_typed<IN_DTYPE>(row_base, idx);
        float4 fu = load_f4_typed<IN_DTYPE>(row_base, K + idx);
        return make_float4(silu_cr(fg.x) * fu.x, silu_cr(fg.y) * fu.y,
                           silu_cr(fg.z) * fu.z, silu_cr(fg.w) * fu.w);
    } else if constexpr (ACT_MODE == 3) {
        float4 fh = load_f4_typed<IN_DTYPE>(row_base, idx);
        float4 fg = load_f4_typed<IN_DTYPE>(row_base, K + idx);
        return make_float4(situ_cr(fh.x, fg.x), situ_cr(fh.y, fg.y),
                           situ_cr(fh.z, fg.z), situ_cr(fh.w, fg.w));
    } else {
        float4 f = load_f4_typed<IN_DTYPE>(row_base, idx);
        return make_float4(gelu_tanh_cr(f.x), gelu_tanh_cr(f.y),
                           gelu_tanh_cr(f.z), gelu_tanh_cr(f.w));
    }
}

__device__ __forceinline__ void h4_cr(float& a, float& b, float& c, float& d) {
    float s0 = a + b, d0 = a - b;
    float s1 = c + d, d1 = c - d;
    a = s0 + s1;
    b = d0 + d1;
    c = s0 - s1;
    d = d0 - d1;
}

__device__ __forceinline__ void transpose4x4_shfl_cr(
    float& x0, float& x1, float& x2, float& x3, int m, int step
) {
    float t0 = (m & 1) ? x0 : x1;
    float t1 = (m & 1) ? x1 : x0;
    float t2 = (m & 1) ? x2 : x3;
    float t3 = (m & 1) ? x3 : x2;
    float p0 = __shfl_xor(t0, step, 32);
    float p1 = __shfl_xor(t2, step, 32);
    float a0 = (m & 1) ? p0 : t1;
    float a1 = (m & 1) ? t1 : p0;
    float a2 = (m & 1) ? p1 : t3;
    float a3 = (m & 1) ? t3 : p1;

    float q0 = (m & 2) ? a0 : a2;
    float q1 = (m & 2) ? a1 : a3;
    float q2 = (m & 2) ? a2 : a0;
    float q3 = (m & 2) ? a3 : a1;
    float r0 = __shfl_xor(q0, step * 2, 32);
    float r1 = __shfl_xor(q1, step * 2, 32);
    x0 = (m & 2) ? r0 : q2;
    x1 = (m & 2) ? r1 : q3;
    x2 = (m & 2) ? q2 : r0;
    x3 = (m & 2) ? q3 : r1;
}

__device__ __forceinline__ uint8_t quant_rne_i8_cr(float v, float sc) {
    float q = rintf(v / sc);
    q = fminf(fmaxf(q, -128.0f), 127.0f);
    return static_cast<uint8_t>(static_cast<int8_t>(static_cast<int32_t>(q)));
}

template <int IN_DTYPE>
__device__ __forceinline__ const void* row_ptr_typed(const void* X, size_t row_elems) {
    if constexpr (IN_DTYPE == 0) return static_cast<const float*>(X) + row_elems;
    else if constexpr (IN_DTYPE == 1) return static_cast<const __half*>(X) + row_elems;
    else return static_cast<const uint16_t*>(X) + row_elems;
}

// Path 1: K <= 4096 register-resident 1-pass (4.1 KiB static LDS, full occupancy)
template <int IN_DTYPE, int ACT_MODE, bool DO_CONVROT>
__launch_bounds__(256)
__global__ void rdna2_convrot256_quant_v2_k4096(
    const void* __restrict__ X,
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
    const size_t row_elems = (ACT_MODE == 1 || ACT_MODE == 3)
        ? (static_cast<size_t>(row) * (2 * K))
        : (static_cast<size_t>(row) * K);
    const void* x_row = row_ptr_typed<IN_DTYPE>(X, row_elems);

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
                float4 f = load_and_act_typed<IN_DTYPE, ACT_MODE>(x_row, K, g * 256 + lt * 4);
                float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
                h4_cr(v0, v1, v2, v3);
                transpose4x4_shfl_cr(v0, v1, v2, v3, lane & 3, 1);
                h4_cr(v0, v1, v2, v3);
                transpose4x4_shfl_cr(v0, v1, v2, v3, (lane >> 2) & 3, 4);
                h4_cr(v0, v1, v2, v3);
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
                h4_cr(v0, v1, v2, v3);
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
                float4 f = load_and_act_typed<IN_DTYPE, ACT_MODE>(x_row, K, i4 * 4);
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
        const int quad_base = lane & ~3;
        const int m = lt & 3;
        const int q = lt >> 2;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int g = it * 4 + g_in_wave4;
            if (g < n_groups) {
                uint32_t my_b =
                    static_cast<uint32_t>(quant_rne_i8_cr(rv[it][0], sc)) |
                    (static_cast<uint32_t>(quant_rne_i8_cr(rv[it][1], sc)) << 8) |
                    (static_cast<uint32_t>(quant_rne_i8_cr(rv[it][2], sc)) << 16) |
                    (static_cast<uint32_t>(quant_rne_i8_cr(rv[it][3], sc)) << 24);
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
                    static_cast<uint32_t>(quant_rne_i8_cr(rv[it][0], sc)) |
                    (static_cast<uint32_t>(quant_rne_i8_cr(rv[it][1], sc)) << 8) |
                    (static_cast<uint32_t>(quant_rne_i8_cr(rv[it][2], sc)) << 16) |
                    (static_cast<uint32_t>(quant_rne_i8_cr(rv[it][3], sc)) << 24);
                y4_row[i4] = static_cast<int32_t>(packed);
            }
        }
    }
}

// Path 2: 4096 < K <= 15360 1-pass dynamic LDS (covers H3 mlp.fc2 K=14336 -> 57,344 B LDS!)
template <int IN_DTYPE, int ACT_MODE, bool DO_CONVROT>
__launch_bounds__(256)
__global__ void rdna2_convrot256_quant_v2_lds1pass(
    const void* __restrict__ X,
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
    const size_t row_elems = (ACT_MODE == 1 || ACT_MODE == 3)
        ? (static_cast<size_t>(row) * (2 * K))
        : (static_cast<size_t>(row) * K);
    const void* x_row = row_ptr_typed<IN_DTYPE>(X, row_elems);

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
                float4 f = load_and_act_typed<IN_DTYPE, ACT_MODE>(x_row, K, base + lt * 4);
                float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
                h4_cr(v0, v1, v2, v3);
                transpose4x4_shfl_cr(v0, v1, v2, v3, lane & 3, 1);
                h4_cr(v0, v1, v2, v3);
                transpose4x4_shfl_cr(v0, v1, v2, v3, (lane >> 2) & 3, 4);
                h4_cr(v0, v1, v2, v3);
                gmem[b3 + 0]  = v0;
                gmem[b3 + 16] = v1;
                gmem[b3 + 32] = v2;
                gmem[b3 + 48] = v3;
            }
            __syncthreads();
            if (g < n_groups) {
                float* gmem = smem + g * 256;
                float v0 = gmem[lt], v1 = gmem[lt + 64], v2 = gmem[lt + 128], v3 = gmem[lt + 192];
                h4_cr(v0, v1, v2, v3);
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
            float4 f = load_and_act_typed<IN_DTYPE, ACT_MODE>(x_row, K, idx);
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
            (static_cast<uint32_t>(quant_rne_i8_cr(f.x, sc))) |
            (static_cast<uint32_t>(quant_rne_i8_cr(f.y, sc)) << 8) |
            (static_cast<uint32_t>(quant_rne_i8_cr(f.z, sc)) << 16) |
            (static_cast<uint32_t>(quant_rne_i8_cr(f.w, sc)) << 24);
        y4_row[i4] = static_cast<int32_t>(packed);
    }
}

// Path 3: Unlimited K (K > 15360, e.g., K=16384, 24576, ...):
// Uses only 4.1 KiB static LDS -> high occupancy, zero LDS overflow, IC-resident 2-pass!
template <int IN_DTYPE, int ACT_MODE, bool DO_CONVROT>
__launch_bounds__(256)
__global__ void rdna2_convrot256_quant_v2_2pass(
    const void* __restrict__ X,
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
    const size_t row_elems = (ACT_MODE == 1 || ACT_MODE == 3)
        ? (static_cast<size_t>(row) * (2 * K))
        : (static_cast<size_t>(row) * K);
    const void* x_row = row_ptr_typed<IN_DTYPE>(X, row_elems);

    float local_max = 0.0f;
    int saw_nan = 0;
    const int n_groups = K >> 8;
    const int g_in_wave4 = tid >> 6;
    const int lt = tid & 63;
    const int b3 = (lt >> 4) * 64 + (lt & 15);

    // Pass 1: find row absmax & NaN
    if constexpr (DO_CONVROT) {
        for (int g_base = 0; g_base < n_groups; g_base += 4) {
            int g = g_base + g_in_wave4;
            if (g < n_groups) {
                float4 f = load_and_act_typed<IN_DTYPE, ACT_MODE>(x_row, K, g * 256 + lt * 4);
                float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
                h4_cr(v0, v1, v2, v3);
                transpose4x4_shfl_cr(v0, v1, v2, v3, lane & 3, 1);
                h4_cr(v0, v1, v2, v3);
                transpose4x4_shfl_cr(v0, v1, v2, v3, (lane >> 2) & 3, 4);
                h4_cr(v0, v1, v2, v3);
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
                h4_cr(v0, v1, v2, v3);
                v0 *= 0.0625f; v1 *= 0.0625f; v2 *= 0.0625f; v3 *= 0.0625f;
                if (isnan(v0) || isnan(v1) || isnan(v2) || isnan(v3)) saw_nan = 1;
                local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            }
            __syncthreads();
        }
    } else {
        const int K4 = K >> 2;
        for (int i4 = tid; i4 < K4; i4 += 256) {
            float4 f = load_and_act_typed<IN_DTYPE, ACT_MODE>(x_row, K, i4 * 4);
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

    // Pass 2: quantize & store directly
    if constexpr (DO_CONVROT) {
        const int quad_base = lane & ~3;
        const int m = lt & 3;
        const int q = lt >> 2;
        for (int g_base = 0; g_base < n_groups; g_base += 4) {
            int g = g_base + g_in_wave4;
            if (g < n_groups) {
                float4 f = load_and_act_typed<IN_DTYPE, ACT_MODE>(x_row, K, g * 256 + lt * 4);
                float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
                h4_cr(v0, v1, v2, v3);
                transpose4x4_shfl_cr(v0, v1, v2, v3, lane & 3, 1);
                h4_cr(v0, v1, v2, v3);
                transpose4x4_shfl_cr(v0, v1, v2, v3, (lane >> 2) & 3, 4);
                h4_cr(v0, v1, v2, v3);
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
                h4_cr(v0, v1, v2, v3);
                v0 *= 0.0625f; v1 *= 0.0625f; v2 *= 0.0625f; v3 *= 0.0625f;
                uint32_t my_b =
                    static_cast<uint32_t>(quant_rne_i8_cr(v0, sc)) |
                    (static_cast<uint32_t>(quant_rne_i8_cr(v1, sc)) << 8) |
                    (static_cast<uint32_t>(quant_rne_i8_cr(v2, sc)) << 16) |
                    (static_cast<uint32_t>(quant_rne_i8_cr(v3, sc)) << 24);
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
            __syncthreads();
        }
    } else {
        const int K4 = K >> 2;
        for (int i4 = tid; i4 < K4; i4 += 256) {
            float4 f = load_and_act_typed<IN_DTYPE, ACT_MODE>(x_row, K, i4 * 4);
            uint32_t packed =
                static_cast<uint32_t>(quant_rne_i8_cr(f.x, sc)) |
                (static_cast<uint32_t>(quant_rne_i8_cr(f.y, sc)) << 8) |
                (static_cast<uint32_t>(quant_rne_i8_cr(f.z, sc)) << 16) |
                (static_cast<uint32_t>(quant_rne_i8_cr(f.w, sc)) << 24);
            y4_row[i4] = static_cast<int32_t>(packed);
        }
    }
}

template <int IN_DTYPE, int ACT_MODE, bool DO_CONVROT>
static int dispatch_convrot_v2(
    const void* X, int8_t* Y, float* S, int M, int K, hipStream_t stream
) {
    if (K <= 4096) {
        hipLaunchKernelGGL((rdna2_convrot256_quant_v2_k4096<IN_DTYPE, ACT_MODE, DO_CONVROT>),
                           dim3(M), dim3(256), 0, stream, X, Y, S, M, K);
    } else if (K <= 15360) {
        size_t smem_bytes = static_cast<size_t>(K) * sizeof(float);
        hipLaunchKernelGGL((rdna2_convrot256_quant_v2_lds1pass<IN_DTYPE, ACT_MODE, DO_CONVROT>),
                           dim3(M), dim3(256), smem_bytes, stream, X, Y, S, M, K);
    } else {
        hipLaunchKernelGGL((rdna2_convrot256_quant_v2_2pass<IN_DTYPE, ACT_MODE, DO_CONVROT>),
                           dim3(M), dim3(256), 0, stream, X, Y, S, M, K);
    }
    return static_cast<int>(hipGetLastError());
}

} // namespace

extern "C" int rdna2_convrot256_quant_v2_launch(
    const void* X, int8_t* Y, float* S,
    int M, int K, int in_dtype, int act_mode, int do_convrot, hipStream_t stream
) {
    if (M <= 0 || M > 16777215 || K <= 0 || !X || !Y || !S) return -1;
    if (in_dtype < 0 || in_dtype > 2) return -2;
    if (act_mode < 0 || act_mode > 3) return -2;
    const uintptr_t x_align_mask = (in_dtype == 0) ? 15u : 7u;
    if (((reinterpret_cast<uintptr_t>(X) & x_align_mask) != 0) ||
        ((reinterpret_cast<uintptr_t>(Y) & 3u) != 0) ||
        ((reinterpret_cast<uintptr_t>(S) & 3u) != 0)) {
        return -4;
    }
    if (do_convrot && (K % 256 != 0)) return -1;
    if (!do_convrot && (K % 4 != 0)) return -1;

    auto dispatch_act = [&](auto dt_c, auto rot_c) -> int {
        constexpr int DT = decltype(dt_c)::value;
        constexpr bool ROT = decltype(rot_c)::value;
        if (act_mode == 0) return dispatch_convrot_v2<DT, 0, ROT>(X, Y, S, M, K, stream);
        if (act_mode == 1) return dispatch_convrot_v2<DT, 1, ROT>(X, Y, S, M, K, stream);
        if (act_mode == 2) return dispatch_convrot_v2<DT, 2, ROT>(X, Y, S, M, K, stream);
        return dispatch_convrot_v2<DT, 3, ROT>(X, Y, S, M, K, stream);
    };

    auto dispatch_rot = [&](auto dt_c) -> int {
        if (do_convrot) return dispatch_act(dt_c, std::true_type{});
        return dispatch_act(dt_c, std::false_type{});
    };

    if (in_dtype == 0) return dispatch_rot(std::integral_constant<int, 0>{});
    if (in_dtype == 1) return dispatch_rot(std::integral_constant<int, 1>{});
    return dispatch_rot(std::integral_constant<int, 2>{});
}
