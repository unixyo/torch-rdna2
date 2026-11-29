// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// Optional v7 casts and weight normalization. Included by rdna2_applio_full.hip.
// No activation/optimizer arithmetic is changed by these kernels.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

template<bool TO_HALF>
__global__ __launch_bounds__(256) void rdna2_v7_cast3(
    const void* in0, const void* in1, const void* in2,
    void* out0, void* out1, void* out2,
    int64_t n0, int64_t n1, int64_t n2,
    int tiles0, int tiles1) {
    int tile = static_cast<int>(blockIdx.x);
    const void* input;
    void* output;
    int64_t count;
    if (tile < tiles0) {
        input = in0; output = out0; count = n0;
    } else if (tile < tiles0 + tiles1) {
        tile -= tiles0;
        input = in1; output = out1; count = n1;
    } else {
        tile -= tiles0 + tiles1;
        input = in2; output = out2; count = n2;
    }
    const int64_t i = static_cast<int64_t>(tile) * 1024 + threadIdx.x * 4;
    const bool aligned = (reinterpret_cast<uintptr_t>(input) % (TO_HALF ? 16 : 8) == 0) &&
                         (reinterpret_cast<uintptr_t>(output) % (TO_HALF ? 8 : 16) == 0);
    if (i + 3 < count && aligned) {
        if constexpr (TO_HALF) {
            const float4 v = *reinterpret_cast<const float4*>(static_cast<const float*>(input) + i);
            auto* dst = reinterpret_cast<__half2*>(static_cast<__half*>(output) + i);
            dst[0] = __floats2half2_rn(v.x, v.y);
            dst[1] = __floats2half2_rn(v.z, v.w);
        } else {
            const auto* src = reinterpret_cast<const __half2*>(static_cast<const __half*>(input) + i);
            const float2 a = __half22float2(src[0]);
            const float2 b = __half22float2(src[1]);
            *reinterpret_cast<float4*>(static_cast<float*>(output) + i) = make_float4(a.x, a.y, b.x, b.y);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (i + j < count) {
                if constexpr (TO_HALF)
                    static_cast<__half*>(output)[i+j] = __float2half_rn(static_cast<const float*>(input)[i+j]);
                else
                    static_cast<float*>(output)[i+j] = __half2float(static_cast<const __half*>(input)[i+j]);
            }
        }
    }
}

extern "C" int rdna2_v7_cast3_launch(
    const void* in0, const void* in1, const void* in2,
    void* out0, void* out1, void* out2,
    int64_t n0, int64_t n1, int64_t n2,
    int to_half, hipStream_t stream) {
    const int t0 = static_cast<int>((n0 + 1023) / 1024);
    const int t1 = static_cast<int>((n1 + 1023) / 1024);
    const int t2 = static_cast<int>((n2 + 1023) / 1024);
    if (t0 + t1 + t2 == 0) return 0;
    if (to_half)
        hipLaunchKernelGGL((rdna2_v7_cast3<true>), dim3(t0+t1+t2), dim3(256), 0, stream,
                          in0,in1,in2,out0,out1,out2,n0,n1,n2,t0,t1);
    else
        hipLaunchKernelGGL((rdna2_v7_cast3<false>), dim3(t0+t1+t2), dim3(256), 0, stream,
                          in0,in1,in2,out0,out1,out2,n0,n1,n2,t0,t1);
    return static_cast<int>(hipGetLastError());
}

// FP32 WN output is deliberately retained. Its detached half shadow is data
// only; each consumer gets an independent autograd cast edge in Python.
__global__ __launch_bounds__(256) void rdna2_v7_weight_norm_shadow(
    const float* __restrict__ v, const float* __restrict__ g,
    float* __restrict__ w, __half* __restrict__ wh,
    float* __restrict__ norms, int cols) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t base = static_cast<int64_t>(row) * cols;
    float sum = 0.0f;
    for (int i = tid * 4; i < cols; i += 1024) {
        const float4 a = *reinterpret_cast<const float4*>(v + base + i);
        sum += a.x*a.x;
        sum += a.y*a.y;
        sum += a.z*a.z;
        sum += a.w*a.w;
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down(sum, offset, 32);
    __shared__ float partial[8];
    __shared__ float factor;
    if ((tid & 31) == 0) partial[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        sum = tid < 8 ? partial[tid] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_down(sum, offset, 32);
        if (tid == 0) {
            const float norm = sqrtf(sum);
            norms[row] = norm;
            factor = g[row] / norm;
        }
    }
    __syncthreads();
    const float scale = factor;
    for (int i = tid * 4; i < cols; i += 1024) {
        const float4 a = *reinterpret_cast<const float4*>(v + base + i);
        float4 b = make_float4(a.x*scale, a.y*scale, a.z*scale, a.w*scale);
        // The FP32 normalized value is an observable rounding boundary. Stop
        // the compiler from folding a scale product into the packed conversion.
        asm volatile("" : "+v"(b.x), "+v"(b.y), "+v"(b.z), "+v"(b.w));
        *reinterpret_cast<float4*>(w + base + i) = b;
        auto* hp = reinterpret_cast<__half2*>(wh + base + i);
        hp[0] = __floats2half2_rn(b.x, b.y);
        hp[1] = __floats2half2_rn(b.z, b.w);
    }
}

extern "C" int rdna2_v7_weight_norm_shadow_launch(
    const void* v, const void* g, void* w, void* wh, void* norms,
    int rows, int cols, hipStream_t stream) {
    if (rows <= 0 || cols <= 0 || (cols & 3)) return -1;
    hipLaunchKernelGGL(rdna2_v7_weight_norm_shadow, dim3(rows), dim3(256), 0, stream,
        static_cast<const float*>(v), static_cast<const float*>(g),
        static_cast<float*>(w), static_cast<__half*>(wh), static_cast<float*>(norms), cols);
    return static_cast<int>(hipGetLastError());
}
