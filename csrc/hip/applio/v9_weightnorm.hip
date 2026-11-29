// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// Descriptor batching of v8 row reductions; arithmetic order is unchanged.
// Include after v8_exact_kernels.hip. No atomics and no cross-row reductions.
#pragma once
#include "v9_weightnorm_descriptor.h"
namespace v9_wn {
__device__ __forceinline__ void rdna2_v8_weight_norm_fwd_small(int launch_row,
    const float* __restrict__ v, const float* __restrict__ g,
    float* __restrict__ w, __half* __restrict__ wh,
    float* __restrict__ norms, int rows, int cols
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5; // 0..7
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = launch_row * 8 + warp;
    if (row >= rows) return;

    const int64_t base = static_cast<int64_t>(row) * cols;
    float r_val[8];
    float sum = 0.0f;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int c = lane + u * 32;
        const float val = (c < cols) ? v[base + c] : 0.0f;
        r_val[u] = val;
        sum = fmaf(val, val, sum);
    }
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) sum += __shfl_xor(sum, sh, 32);

    const float norm = sqrtf(sum);
    if (lane == 0 && norms != nullptr) norms[row] = norm;
    const float scale = (norm > 0.0f) ? (g[row] / norm) : 0.0f;

    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int c = lane + u * 32;
        if (c < cols) {
            float b = r_val[u] * scale;
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(b));
#endif
            w[base + c] = b;
            wh[base + c] = __float2half_rn(b);
        }
    }
}
template<int MAX_CHUNKS, bool WRITE_W>
__device__ __forceinline__ void rdna2_v8_weight_norm_fwd_reg(int launch_row,
    const float* __restrict__ v, const float* __restrict__ g,
    float* __restrict__ w, __half* __restrict__ wh,
    float* __restrict__ norms, int cols
) {
    const int row = launch_row;
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t base = static_cast<int64_t>(row) * cols;

    float4 rv[MAX_CHUNKS];
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < MAX_CHUNKS; ++k) {
        const int idx = k * 1024 + tid * 4;
        if (idx < cols) {
            const float4 a = *reinterpret_cast<const float4*>(v + base + idx);
            rv[k] = a;
            sum = fmaf(a.x, a.x, sum);
            sum = fmaf(a.y, a.y, sum);
            sum = fmaf(a.z, a.z, sum);
            sum = fmaf(a.w, a.w, sum);
        } else {
            rv[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_down(sum, offset, 32);
    __shared__ float partial[8];
    __shared__ float factor;
    if ((tid & 31) == 0) partial[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        sum = (tid < 8) ? partial[tid] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_down(sum, offset, 32);
        if (tid == 0) {
            const float norm = sqrtf(sum);
            if (norms != nullptr) norms[row] = norm;
            factor = (norm > 0.0f) ? (g[row] / norm) : 0.0f;
        }
    }
    __syncthreads();
    const float scale = factor;

    #pragma unroll
    for (int k = 0; k < MAX_CHUNKS; ++k) {
        const int idx = k * 1024 + tid * 4;
        if (idx < cols) {
            float4 b = make_float4(rv[k].x * scale, rv[k].y * scale, rv[k].z * scale, rv[k].w * scale);
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(b.x), "+v"(b.y), "+v"(b.z), "+v"(b.w));
#endif
            if constexpr (WRITE_W) {
                *reinterpret_cast<float4*>(w + base + idx) = b;
            }
            auto* hp = reinterpret_cast<__half2*>(wh + base + idx);
            hp[0] = __floats2half2_rn(b.x, b.y);
            hp[1] = __floats2half2_rn(b.z, b.w);
        }
    }
}
__device__ __forceinline__ void rdna2_v8_weight_norm_fwd_general(int launch_row,
    const float* __restrict__ v, const float* __restrict__ g,
    float* __restrict__ w, __half* __restrict__ wh,
    float* __restrict__ norms, int cols
) {
    const int row = launch_row;
    const int tid = static_cast<int>(threadIdx.x);
    const float* v_row = v + static_cast<int64_t>(row) * cols;
    float* w_row = w + static_cast<int64_t>(row) * cols;
    __half* wh_row = wh + static_cast<int64_t>(row) * cols;

    const bool aln = ((reinterpret_cast<uintptr_t>(v_row) & 15u) == 0u) &&
                     ((reinterpret_cast<uintptr_t>(w_row) & 15u) == 0u) &&
                     ((reinterpret_cast<uintptr_t>(wh_row) & 7u) == 0u);
    const int vec_cols = aln ? (cols & ~3) : 0;

    float sum = 0.0f;
    for (int i = tid * 4; i < vec_cols; i += 1024) {
        const float4 a = *reinterpret_cast<const float4*>(v_row + i);
        sum = fmaf(a.x, a.x, sum);
        sum = fmaf(a.y, a.y, sum);
        sum = fmaf(a.z, a.z, sum);
        sum = fmaf(a.w, a.w, sum);
    }
    for (int i = vec_cols + tid; i < cols; i += 256) {
        const float val = v_row[i];
        sum = fmaf(val, val, sum);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_down(sum, offset, 32);
    __shared__ float partial[8];
    __shared__ float factor;
    if ((tid & 31) == 0) partial[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        sum = (tid < 8) ? partial[tid] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_down(sum, offset, 32);
        if (tid == 0) {
            const float norm = sqrtf(sum);
            if (norms != nullptr) norms[row] = norm;
            factor = (norm > 0.0f) ? (g[row] / norm) : 0.0f;
        }
    }
    __syncthreads();
    const float scale = factor;

    for (int i = tid * 4; i < vec_cols; i += 1024) {
        const float4 a = *reinterpret_cast<const float4*>(v_row + i);
        float4 b = make_float4(a.x * scale, a.y * scale, a.z * scale, a.w * scale);
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(b.x), "+v"(b.y), "+v"(b.z), "+v"(b.w));
#endif
        *reinterpret_cast<float4*>(w_row + i) = b;
        auto* hp = reinterpret_cast<__half2*>(wh_row + i);
        hp[0] = __floats2half2_rn(b.x, b.y);
        hp[1] = __floats2half2_rn(b.z, b.w);
    }
    for (int i = vec_cols + tid; i < cols; i += 256) {
        float b = v_row[i] * scale;
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(b));
#endif
        w_row[i] = b;
        wh_row[i] = __float2half_rn(b);
    }
}
template<bool NEED_V, bool NEED_G>
__device__ __forceinline__ void rdna2_v8_weight_norm_bwd_small(int launch_row,
    const float* __restrict__ grad_w,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ norms,
    float* __restrict__ grad_v,
    float* __restrict__ grad_g,
    int rows, int cols
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = launch_row * 8 + warp;
    if (row >= rows) return;

    const int64_t base = static_cast<int64_t>(row) * cols;
    float gw_r[8], v_r[8];
    float dot = 0.0f;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int c = lane + u * 32;
        const float gwv = (c < cols) ? grad_w[base + c] : 0.0f;
        const float vv  = (c < cols) ? v[base + c] : 0.0f;
        gw_r[u] = gwv;
        v_r[u]  = vv;
        dot = fmaf(gwv, vv, dot);
    }
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) dot += __shfl_xor(dot, sh, 32);

    const float norm = norms[row];
    const float inv_n = (norm > 0.0f) ? (1.0f / norm) : 0.0f;
    if constexpr (NEED_G) {
        if (lane == 0) grad_g[row] = dot * inv_n;
    }
    if constexpr (NEED_V) {
        const float gv = g[row];
        const float s1 = gv * inv_n;
        const float s2 = gv * dot * (inv_n * inv_n * inv_n);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int c = lane + u * 32;
            if (c < cols) {
                grad_v[base + c] = fmaf(s1, gw_r[u], -s2 * v_r[u]);
            }
        }
    }
}
template<int MAX_CHUNKS, bool NEED_V, bool NEED_G>
__device__ __forceinline__ void rdna2_v8_weight_norm_bwd_reg(int launch_row,
    const float* __restrict__ grad_w,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ norms,
    float* __restrict__ grad_v,
    float* __restrict__ grad_g,
    int cols
) {
    const int row = launch_row;
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t base = static_cast<int64_t>(row) * cols;

    float4 gw_r[MAX_CHUNKS];
    float4 v_r[MAX_CHUNKS];
    float dot = 0.0f;
    #pragma unroll
    for (int k = 0; k < MAX_CHUNKS; ++k) {
        const int idx = k * 1024 + tid * 4;
        if (idx < cols) {
            const float4 gwa = *reinterpret_cast<const float4*>(grad_w + base + idx);
            const float4 va  = *reinterpret_cast<const float4*>(v + base + idx);
            gw_r[k] = gwa;
            v_r[k]  = va;
            dot = fmaf(gwa.x, va.x, dot);
            dot = fmaf(gwa.y, va.y, dot);
            dot = fmaf(gwa.z, va.z, dot);
            dot = fmaf(gwa.w, va.w, dot);
        } else {
            gw_r[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            v_r[k]  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) dot += __shfl_down(dot, sh, 32);
    __shared__ float partial[8];
    __shared__ float s1_sh, s2_sh;
    if ((tid & 31) == 0) partial[tid >> 5] = dot;
    __syncthreads();
    if (tid < 32) {
        dot = (tid < 8) ? partial[tid] : 0.0f;
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) dot += __shfl_down(dot, sh, 32);
        if (tid == 0) {
            const float norm = norms[row];
            const float inv_n = (norm > 0.0f) ? (1.0f / norm) : 0.0f;
            if constexpr (NEED_G) grad_g[row] = dot * inv_n;
            if constexpr (NEED_V) {
                const float gv = g[row];
                s1_sh = gv * inv_n;
                s2_sh = gv * dot * (inv_n * inv_n * inv_n);
            }
        }
    }
    if constexpr (NEED_V) {
        __syncthreads();
        const float s1 = s1_sh, s2 = s2_sh;
        #pragma unroll
        for (int k = 0; k < MAX_CHUNKS; ++k) {
            const int idx = k * 1024 + tid * 4;
            if (idx < cols) {
                *reinterpret_cast<float4*>(grad_v + base + idx) = make_float4(
                    fmaf(s1, gw_r[k].x, -s2 * v_r[k].x), fmaf(s1, gw_r[k].y, -s2 * v_r[k].y),
                    fmaf(s1, gw_r[k].z, -s2 * v_r[k].z), fmaf(s1, gw_r[k].w, -s2 * v_r[k].w));
            }
        }
    }
}
template<bool NEED_V, bool NEED_G>
__device__ __forceinline__ void rdna2_v8_weight_norm_bwd_general(int launch_row,
    const float* __restrict__ grad_w,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ norms,
    float* __restrict__ grad_v,
    float* __restrict__ grad_g,
    int cols
) {
    const int row = launch_row;
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t base = static_cast<int64_t>(row) * cols;
    const float* gw_row = grad_w + base;
    const float* v_row  = v + base;
    float* gv_row = NEED_V ? (grad_v + base) : nullptr;

    const bool aln = ((reinterpret_cast<uintptr_t>(gw_row) & 15u) == 0u) &&
                     ((reinterpret_cast<uintptr_t>(v_row) & 15u) == 0u) &&
                     (!NEED_V || ((reinterpret_cast<uintptr_t>(gv_row) & 15u) == 0u));
    const int vec_cols = aln ? (cols & ~3) : 0;

    float dot = 0.0f;
    for (int i = tid * 4; i < vec_cols; i += 1024) {
        const float4 a = *reinterpret_cast<const float4*>(gw_row + i);
        const float4 b = *reinterpret_cast<const float4*>(v_row + i);
        dot = fmaf(a.x, b.x, dot);
        dot = fmaf(a.y, b.y, dot);
        dot = fmaf(a.z, b.z, dot);
        dot = fmaf(a.w, b.w, dot);
    }
    for (int i = vec_cols + tid; i < cols; i += 256) {
        dot = fmaf(gw_row[i], v_row[i], dot);
    }

    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) dot += __shfl_down(dot, sh, 32);
    __shared__ float partial[8];
    __shared__ float s1_sh, s2_sh;
    if ((tid & 31) == 0) partial[tid >> 5] = dot;
    __syncthreads();
    if (tid < 32) {
        dot = (tid < 8) ? partial[tid] : 0.0f;
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) dot += __shfl_down(dot, sh, 32);
        if (tid == 0) {
            const float norm = norms[row];
            const float inv_n = (norm > 0.0f) ? (1.0f / norm) : 0.0f;
            if constexpr (NEED_G) grad_g[row] = dot * inv_n;
            if constexpr (NEED_V) {
                const float gv = g[row];
                s1_sh = gv * inv_n;
                s2_sh = gv * dot * (inv_n * inv_n * inv_n);
            }
        }
    }
    if constexpr (NEED_V) {
        __syncthreads();
        const float s1 = s1_sh, s2 = s2_sh;
        for (int i = tid * 4; i < vec_cols; i += 1024) {
            const float4 a = *reinterpret_cast<const float4*>(gw_row + i);
            const float4 b = *reinterpret_cast<const float4*>(v_row + i);
            *reinterpret_cast<float4*>(gv_row + i) = make_float4(
                fmaf(s1, a.x, -s2 * b.x), fmaf(s1, a.y, -s2 * b.y),
                fmaf(s1, a.z, -s2 * b.z), fmaf(s1, a.w, -s2 * b.w));
        }
        for (int i = vec_cols + tid; i < cols; i += 256) {
            gv_row[i] = fmaf(s1, gw_row[i], -s2 * v_row[i]);
        }
    }
}

__device__ __forceinline__ int find_tensor(const ApplioV9WnBatch& batch, int block) {
    // Uniform per workgroup; descriptors reside in kernel arguments, no H2D copy.
    int lo = 0, hi = batch.count;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) / 2;
        if (block < batch.desc[mid].first_block) hi = mid;
        else lo = mid;
    }
    return lo;
}

__launch_bounds__(256)
__global__ void forward(ApplioV9WnBatch batch) {
    const int block = static_cast<int>(blockIdx.x);
    const auto& d = batch.desc[find_tensor(batch, block)];
    const int row = block - d.first_block;
    const auto* v = reinterpret_cast<const float*>(d.v);
    const auto* g = reinterpret_cast<const float*>(d.g);
    auto* w = reinterpret_cast<float*>(d.w);
    auto* wh = reinterpret_cast<__half*>(d.wh);
    auto* n = reinterpret_cast<float*>(d.norms);
    if (d.kind == 0) {
        rdna2_v8_weight_norm_fwd_small(row, v, g, w, wh, n, d.rows, d.cols);
    } else if (d.kind == 1) {
        if (w) rdna2_v8_weight_norm_fwd_reg<2, true>(row, v, g, w, wh, n, d.cols);
        else rdna2_v8_weight_norm_fwd_reg<2, false>(row, v, g, w, wh, n, d.cols);
    } else if (d.kind == 2) {
        if (w) rdna2_v8_weight_norm_fwd_reg<5, true>(row, v, g, w, wh, n, d.cols);
        else rdna2_v8_weight_norm_fwd_reg<5, false>(row, v, g, w, wh, n, d.cols);
    } else {
        rdna2_v8_weight_norm_fwd_general(row, v, g, w, wh, n, d.cols);
    }
}

template<bool NV, bool NG>
__device__ __forceinline__ void backward_one(const ApplioV9WnDesc& d, int row) {
    const auto* gw = reinterpret_cast<const float*>(d.gw);
    const auto* v = reinterpret_cast<const float*>(d.v);
    const auto* g = reinterpret_cast<const float*>(d.g);
    const auto* n = reinterpret_cast<const float*>(d.norms);
    auto* gv = reinterpret_cast<float*>(d.gv);
    auto* gg = reinterpret_cast<float*>(d.gg);
    if (d.kind == 0)
        rdna2_v8_weight_norm_bwd_small<NV, NG>(row, gw, v, g, n, gv, gg, d.rows, d.cols);
    else if (d.kind == 1)
        rdna2_v8_weight_norm_bwd_reg<2, NV, NG>(row, gw, v, g, n, gv, gg, d.cols);
    else if (d.kind == 2)
        rdna2_v8_weight_norm_bwd_reg<5, NV, NG>(row, gw, v, g, n, gv, gg, d.cols);
    else
        rdna2_v8_weight_norm_bwd_general<NV, NG>(row, gw, v, g, n, gv, gg, d.cols);
}

__launch_bounds__(256)
__global__ void backward(ApplioV9WnBatch batch) {
    const int block = static_cast<int>(blockIdx.x);
    const auto& d = batch.desc[find_tensor(batch, block)];
    const int row = block - d.first_block;
    if (d.gv && d.gg) backward_one<true, true>(d, row);
    else if (d.gv) backward_one<true, false>(d, row);
    else if (d.gg) backward_one<false, true>(d, row);
}
} // namespace v9_wn

extern "C" int v9_weightnorm_fwd_batch_launch(const ApplioV9WnBatch* host, hipStream_t stream) {
    if (!host || host->count < 1 || host->count > 32 || host->blocks < 1) return -1;
    if (!grid_ok(dim3(host->blocks))) return -3;
    hipLaunchKernelGGL(v9_wn::forward, dim3(host->blocks), dim3(256), 0, stream, *host);
    return static_cast<int>(hipGetLastError());
}

extern "C" int v9_weightnorm_bwd_batch_launch(const ApplioV9WnBatch* host, hipStream_t stream) {
    if (!host || host->count < 1 || host->count > 32 || host->blocks < 1) return -1;
    if (!grid_ok(dim3(host->blocks))) return -3;
    hipLaunchKernelGGL(v9_wn::backward, dim3(host->blocks), dim3(256), 0, stream, *host);
    return static_cast<int>(hipGetLastError());
}
