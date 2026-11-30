// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// Exact FP16-stage Wan per-pixel RMS normalization, optionally followed by SiLU.
// This is not GroupNorm: each wave reduces one pixel's channel vector.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include "../common/causal_vae_aux_v04.h"

namespace {
__device__ __forceinline__ float round_half(float x) {
    return __half2float(__float2half_rn(x));
}

template<int C>
__global__ __launch_bounds__(256) void wan_norm_staged(
    const __half* __restrict__ x, const __half* __restrict__ gamma,
    const __half* __restrict__ bias, __half* __restrict__ y,
    int rows, float scale, int do_silu
) {
    constexpr int PAIRS = (C + 63) / 64;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const __half2* xp = reinterpret_cast<const __half2*>(x + static_cast<int64_t>(row) * C);
    __half2* yp = reinterpret_cast<__half2*>(y + static_cast<int64_t>(row) * C);
    float2 values[PAIRS];
    float sum = 0.0f;
    #pragma unroll
    for (int i=0; i<PAIRS; ++i) {
        const int pair = lane + i*32;
        float2 v = make_float2(0.0f, 0.0f);
        if (pair < C/2) v = __half22float2(xp[pair]);
        values[i] = v;
        sum = fmaf(v.x, v.x, sum);
        sum = fmaf(v.y, v.y, sum);
    }
    #pragma unroll
    for (int shift=16; shift>0; shift>>=1)
        sum += __shfl_xor(sum, shift, 32);

    // ATen NormTwoOps accumulates FP32 but returns Half. Its subsequent
    // clamp_min(1e-12) rounds the threshold to Half zero, so even zero-vector
    // NaN behavior is preserved by the staged division.
    const float norm = round_half(sqrtf(sum));
    #pragma unroll
    for (int i=0; i<PAIRS; ++i) {
        const int pair = lane + i*32;
        if (pair < C/2) {
            const float2 g = __half22float2(
                reinterpret_cast<const __half2*>(gamma)[pair]);
            const float2 b = bias ? __half22float2(
                reinterpret_cast<const __half2*>(bias)[pair]) : make_float2(0.0f,0.0f);
            const float2 v = values[i];
            float a0 = round_half(v.x / norm);
            float a1 = round_half(v.y / norm);
            // Python float scalar is retained in opmath FP32 by ATen's
            // AUnaryFunctor, unlike gamma which is read from a Half tensor.
            a0 = round_half(a0 * scale);
            a1 = round_half(a1 * scale);
            a0 = round_half(a0 * g.x);
            a1 = round_half(a1 * g.y);
            a0 = round_half(a0 + b.x);
            a1 = round_half(a1 + b.y);
            if (do_silu) {
                a0 = a0 / (1.0f + expf(-a0));
                a1 = a1 / (1.0f + expf(-a1));
            }
            yp[pair] = __floats2half2_rn(a0, a1);
        }
    }
}

template<int C>
int launch_norm(const __half* x,const __half* gamma,const __half* bias,__half* y,
                int64_t rows,float scale,int silu,hipStream_t stream) {
    // Input+output+small gamma/bias slab <=112 MiB, no staging allocation.
    constexpr int64_t max_rows = ((112LL*1024*1024 - 4*C)/(4*C)/8)*8;
    for (int64_t first=0; first<rows; first+=max_rows) {
        const int count = static_cast<int>(std::min<int64_t>(max_rows,rows-first));
        hipLaunchKernelGGL((wan_norm_staged<C>), dim3((count+7)/8), dim3(256), 0, stream,
                          x+first*C,gamma,bias,y+first*C,count,scale,silu);
        const hipError_t e = hipGetLastError();
        if(e != hipSuccess) return static_cast<int>(e);
    }
    return 0;
}
} // namespace

extern "C" int rdna2_causal_vae_norm_v04(
    const void* x,const void* gamma,const void* bias,void* y,
    int64_t rows,int channels,float scale,int do_silu,void* stream) {
    if(!x || !gamma || !y || rows<=0 || !std::isfinite(scale) ||
       (do_silu!=0 && do_silu!=1)) return -1;
    const auto* xp=static_cast<const __half*>(x);
    const auto* gp=static_cast<const __half*>(gamma);
    const auto* bp=static_cast<const __half*>(bias);
    auto* yp=static_cast<__half*>(y);
    hipStream_t s=static_cast<hipStream_t>(stream);
    switch(channels) {
        case 64: return launch_norm<64>(xp,gp,bp,yp,rows,scale,do_silu,s);
        case 144:return launch_norm<144>(xp,gp,bp,yp,rows,scale,do_silu,s);
        case 288:return launch_norm<288>(xp,gp,bp,yp,rows,scale,do_silu,s);
        case 576:return launch_norm<576>(xp,gp,bp,yp,rows,scale,do_silu,s);
        case 1152:return launch_norm<1152>(xp,gp,bp,yp,rows,scale,do_silu,s);
        case 96: return launch_norm<96>(xp,gp,bp,yp,rows,scale,do_silu,s);
        case 128:return launch_norm<128>(xp,gp,bp,yp,rows,scale,do_silu,s);
        case 192:return launch_norm<192>(xp,gp,bp,yp,rows,scale,do_silu,s);
        case 256:return launch_norm<256>(xp,gp,bp,yp,rows,scale,do_silu,s);
        case 384:return launch_norm<384>(xp,gp,bp,yp,rows,scale,do_silu,s);
        case 512:return launch_norm<512>(xp,gp,bp,yp,rows,scale,do_silu,s);
        default:return -2;
    }
}
