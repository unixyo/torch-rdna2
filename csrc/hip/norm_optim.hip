// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

// ============================================================================
// Direct RDNA2 (gfx1030) Wave32 Training Fused Elementwise/Norm Kernels (Fwd + Bwd)
// 1. Fused RMSNorm Forward & Backward (FP16/FP32 -> FP32 stats, 1-pass LDS/reg)
// 2. Fused SwiGLU Forward & Backward (y = silu(g) * u; dg, du in 1 pass, zero intermediate)
// ============================================================================

// ----------------------------------------------------------------------------
// 1A. RMSNorm Forward (FP16 input/output/weight, FP32 inv_rms saved for bwd)
//     Supports D up to 8192 cleanly with 256 threads (8 waves).
// ----------------------------------------------------------------------------
__launch_bounds__(256)
__global__ void rdna2_rmsnorm_fp16_fwd(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    __half* __restrict__ Y,
    float* __restrict__ RSTD, // [M] saved 1/rms for backward
    int M, int D, float eps
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int D2 = D >> 1;
    const __half2* x2 = reinterpret_cast<const __half2*>(X + static_cast<size_t>(row) * D);
    const __half2* w2 = reinterpret_cast<const __half2*>(W);
    __half2* y2 = reinterpret_cast<__half2*>(Y + static_cast<size_t>(row) * D);

    float ss = 0.0f;
    for (int i = tid; i < D2; i += 256) {
        float2 v = __half22float2(x2[i]);
        ss += v.x * v.x + v.y * v.y;
    }
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) ss += __shfl_xor(ss, sh, 32);
    __shared__ float wsum[8];
    if ((tid & 31) == 0) wsum[tid >> 5] = ss;
    __syncthreads();
    float tot = (tid < 8) ? wsum[tid] : 0.0f;
    #pragma unroll
    for (int sh = 4; sh > 0; sh >>= 1) tot += __shfl_xor(tot, sh, 32);
    if (tid == 0) {
        float rstd = rsqrtf(tot / static_cast<float>(D) + eps);
        wsum[0] = rstd;
        if (RSTD != nullptr) RSTD[row] = rstd;
    }
    __syncthreads();
    const float rstd = wsum[0];
    for (int i = tid; i < D2; i += 256) {
        float2 v = __half22float2(x2[i]);
        float2 w = __half22float2(w2[i]);
        y2[i] = __floats2half2_rn(v.x * rstd * w.x, v.y * rstd * w.y);
    }
}

// ----------------------------------------------------------------------------
// 1B. RMSNorm Backward (dX in 1 pass + partial dW per block -> deterministic reduce)
//     dX_i = rstd * (dY_i * W_i - x_i * rstd^2 * mean(dY * W * x))
//     dW_j = sum_row (dY_{row,j} * x_{row,j} * rstd_{row})
// ----------------------------------------------------------------------------
__launch_bounds__(256)
__global__ void rdna2_rmsnorm_fp16_bwd_dx(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    const __half* __restrict__ dY,
    const float* __restrict__ RSTD,
    __half* __restrict__ dX,
    float* __restrict__ dW_partial, // [n_groups, D] FP32
    int M, int D, int n_groups
) {
    const int grp = blockIdx.x;
    const int tid = threadIdx.x;
    const int D2 = D >> 1;
    const int rows_per = (M + n_groups - 1) / n_groups;
    const int r0 = grp * rows_per;
    const int r1 = min(r0 + rows_per, M);

    const __half2* w2 = reinterpret_cast<const __half2*>(W);
    float* dw_grp = dW_partial + static_cast<size_t>(grp) * D;

    // Zero partial dW for this group
    for (int i = tid; i < D; i += 256) dw_grp[i] = 0.0f;
    __syncthreads();

    __shared__ float wsum[8];
    for (int row = r0; row < r1; ++row) {
        const float rstd = RSTD[row];
        const __half2* x2  = reinterpret_cast<const __half2*>(X  + static_cast<size_t>(row) * D);
        const __half2* dy2 = reinterpret_cast<const __half2*>(dY + static_cast<size_t>(row) * D);
        __half2* dx2 = reinterpret_cast<__half2*>(dX + static_cast<size_t>(row) * D);

        float dot = 0.0f;
        for (int i = tid; i < D2; i += 256) {
            float2 vx = __half22float2(x2[i]);
            float2 vy = __half22float2(dy2[i]);
            float2 vw = __half22float2(w2[i]);
            dot += (vy.x * vw.x) * vx.x + (vy.y * vw.y) * vx.y;
            dw_grp[i * 2 + 0] += vy.x * vx.x * rstd;
            dw_grp[i * 2 + 1] += vy.y * vx.y * rstd;
        }
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) dot += __shfl_xor(dot, sh, 32);
        if ((tid & 31) == 0) wsum[tid >> 5] = dot;
        __syncthreads();
        float tot = (tid < 8) ? wsum[tid] : 0.0f;
        #pragma unroll
        for (int sh = 4; sh > 0; sh >>= 1) tot += __shfl_xor(tot, sh, 32);
        if (tid == 0) wsum[0] = (tot / static_cast<float>(D)) * (rstd * rstd);
        __syncthreads();
        const float coeff = wsum[0];

        for (int i = tid; i < D2; i += 256) {
            float2 vx = __half22float2(x2[i]);
            float2 vy = __half22float2(dy2[i]);
            float2 vw = __half22float2(w2[i]);
            float gx = rstd * (vy.x * vw.x - vx.x * coeff);
            float gy = rstd * (vy.y * vw.y - vx.y * coeff);
            dx2[i] = __floats2half2_rn(gx, gy);
        }
        __syncthreads();
    }
}

__launch_bounds__(256)
__global__ void rdna2_rmsnorm_dw_reduce(
    const float* __restrict__ dW_partial,
    __half* __restrict__ dW,
    int n_groups, int D
) {
    int col = blockIdx.x * 256 + threadIdx.x;
    if (col >= D) return;
    float s = 0.0f;
    for (int g = 0; g < n_groups; ++g) s += dW_partial[static_cast<size_t>(g) * D + col];
    dW[col] = __float2half(s);
}

// ----------------------------------------------------------------------------
// 2A & 2B. Fused SwiGLU Forward & Backward (Input [M, 2*K] contiguous -> Output [M, K])
//   y = silu(g) * u = (g * sigmoid(g)) * u
//   du = dy * silu(g)
//   dg = dy * u * sigmoid(g) * (1 + g * (1 - sigmoid(g)))
//   Vectorized half2, single pass!
// ----------------------------------------------------------------------------
__launch_bounds__(256)
__global__ void rdna2_swiglu_fp16_fwd(
    const __half* __restrict__ X, // [M, 2*K]
    __half* __restrict__ Y,       // [M, K]
    int M, int K
) {
    const int K2 = K >> 1;
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * K2;
    if (idx >= total) return;
    const int row = static_cast<int>(idx / K2);
    const int col2 = static_cast<int>(idx % K2);
    const __half2* xrow = reinterpret_cast<const __half2*>(X + static_cast<size_t>(row) * (2 * K));
    float2 g = __half22float2(xrow[col2]);
    float2 u = __half22float2(xrow[K2 + col2]);
    float y0 = (g.x / (1.0f + __expf(-g.x))) * u.x;
    float y1 = (g.y / (1.0f + __expf(-g.y))) * u.y;
    reinterpret_cast<__half2*>(Y)[idx] = __floats2half2_rn(y0, y1);
}

__launch_bounds__(256)
__global__ void rdna2_swiglu_fp16_bwd(
    const __half* __restrict__ X,  // [M, 2*K]
    const __half* __restrict__ dY, // [M, K]
    __half* __restrict__ dX,       // [M, 2*K]
    int M, int K
) {
    const int K2 = K >> 1;
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * K2;
    if (idx >= total) return;
    const int row = static_cast<int>(idx / K2);
    const int col2 = static_cast<int>(idx % K2);
    const __half2* xrow = reinterpret_cast<const __half2*>(X + static_cast<size_t>(row) * (2 * K));
    __half2* dxrow = reinterpret_cast<__half2*>(dX + static_cast<size_t>(row) * (2 * K));
    float2 g  = __half22float2(xrow[col2]);
    float2 u  = __half22float2(xrow[K2 + col2]);
    float2 dy = __half22float2(reinterpret_cast<const __half2*>(dY)[idx]);

    float s0 = 1.0f / (1.0f + __expf(-g.x));
    float s1 = 1.0f / (1.0f + __expf(-g.y));
    float silu0 = g.x * s0;
    float silu1 = g.y * s1;
    float du0 = dy.x * silu0;
    float du1 = dy.y * silu1;
    float dg0 = dy.x * u.x * s0 * (1.0f + g.x * (1.0f - s0));
    float dg1 = dy.y * u.y * s1 * (1.0f + g.y * (1.0f - s1));
    dxrow[col2]      = __floats2half2_rn(dg0, dg1);
    dxrow[K2 + col2] = __floats2half2_rn(du0, du1);
}

extern "C" {

int rdna2_rmsnorm_fwd_launch(
    const __half* X, const __half* W, __half* Y, float* RSTD,
    int M, int D, float eps, hipStream_t stream
) {
    if ((D & 1) != 0) return -1;
    hipLaunchKernelGGL(rdna2_rmsnorm_fp16_fwd, dim3(M), dim3(256), 0, stream, X, W, Y, RSTD, M, D, eps);
    return static_cast<int>(hipGetLastError());
}

int rdna2_rmsnorm_bwd_launch(
    const __half* X, const __half* W, const __half* dY, const float* RSTD,
    __half* dX, __half* dW, float* dW_partial,
    int M, int D, int n_groups, hipStream_t stream
) {
    if ((D & 1) != 0) return -1;
    hipLaunchKernelGGL(rdna2_rmsnorm_fp16_bwd_dx, dim3(n_groups), dim3(256), 0, stream, X, W, dY, RSTD, dX, dW_partial, M, D, n_groups);
    hipLaunchKernelGGL(rdna2_rmsnorm_dw_reduce, dim3((D + 255) / 256), dim3(256), 0, stream, dW_partial, dW, n_groups, D);
    return static_cast<int>(hipGetLastError());
}

int rdna2_swiglu_fwd_launch(
    const __half* X, __half* Y, int M, int K, hipStream_t stream
) {
    if ((K & 1) != 0) return -1;
    size_t tot = static_cast<size_t>(M) * (K >> 1);
    hipLaunchKernelGGL(rdna2_swiglu_fp16_fwd, dim3((tot + 255) / 256), dim3(256), 0, stream, X, Y, M, K);
    return static_cast<int>(hipGetLastError());
}

int rdna2_swiglu_bwd_launch(
    const __half* X, const __half* dY, __half* dX, int M, int K, hipStream_t stream
) {
    if ((K & 1) != 0) return -1;
    size_t tot = static_cast<size_t>(M) * (K >> 1);
    hipLaunchKernelGGL(rdna2_swiglu_fp16_bwd, dim3((tot + 255) / 256), dim3(256), 0, stream, X, dY, dX, M, K);
    return static_cast<int>(hipGetLastError());
}

}
