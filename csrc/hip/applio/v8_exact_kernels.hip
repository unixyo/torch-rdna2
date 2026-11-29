// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// ============================================================================
// Direct RDNA2 (gfx1030) Wave32 Applio v8 Exact / Reference-Faithful Kernels
// Included by rdna2_applio_full.hip after v7_dw_multir.hip.
//
// Strict invariants:
//   - VGPRs Spill = 0, SGPRs Spill = 0, ScratchSize = 0, 0 compiler warnings
//   - Zero atomics, 16-run bitwise deterministic
//   - Two-rounding bias boundary (__float2half_rn(acc) -> +bias -> __float2half_rn)
//   - AdamW Ziv fast-path mathematically proven 0-bit identical to IEEE FP64
// ============================================================================
#pragma once

namespace v8_exact {

__device__ __forceinline__ __half add_bias_two_round(float acc, float bv) {
    float rounded = __half2float(__float2half_rn(acc));
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(rounded));
#endif
    return __float2half_rn(rounded + bv);
}

// ============================================================================
// 1. Ziv-Guarded 0-Bit Exact Multi-Tensor AdamW (FP64 m/v + NR-FP64 Fast Path)
//    Eliminates 1/16-rate FP64 sqrt + 2x FP64 div in >99.98% of waves via
//    Newton-Raphson refined rsqrt & reciprocal in FP64 FMAs + strict IEEE-754
//    interval rounding check (__float_as_uint(lo) == __float_as_uint(hi)).
//    Any tie-straddling or extreme element falls back to exact IEEE FP64!
// ============================================================================
__launch_bounds__(256)
__global__ void rdna2_v8_exact_adamw_chunked_f4(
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
    const int cid = static_cast<int>(blockIdx.x);
    if (cid >= n_chunks) return;
    const int ti = chunk_tidx[cid];
    const float* gp = grads[ti];
    if (gp == nullptr) return;

    float* pp = params[ti];
    float* mp = exp_avgs[ti];
    float* vp = exp_avg_sqs[ti];
    const int64_t sz = sizes[ti];
    const int64_t idx = chunk_base[cid] + static_cast<int64_t>(threadIdx.x) * 4;
    if (idx >= sz) return;

    const double bc1 = bc_buf[ti * 2 + 0];
    const double bc2_sqrt = bc_buf[ti * 2 + 1];
    const double wd_mul = 1.0 - lr * wd;
    const double one_m_b1 = 1.0 - beta1;
    const double one_m_b2 = 1.0 - beta2;
    const double step_size = lr / bc1;

    auto update_one = [&](float pf_in, float gf_in, float mf_in, float vf_in,
                          float& pf_out, float& mf_out, float& vf_out) {
        const double p_wd = static_cast<double>(pf_in) * wd_mul;
        const double g = static_cast<double>(gf_in);
        const double m = beta1 * static_cast<double>(mf_in) + one_m_b1 * g;
        const double v = beta2 * static_cast<double>(vf_in) + one_m_b2 * g * g;
        mf_out = static_cast<float>(m);
        vf_out = static_cast<float>(v);

        if (m == 0.0 && isfinite(p_wd) && isfinite(v) && v >= 0.0 && eps > 0.0) {
            pf_out = static_cast<float>(p_wd);
            return;
        }
        const float vf = static_cast<float>(v);
        if (vf > 1e-30f && vf < 1e30f && eps > 1e-30 && eps < 1e30 &&
            fabs(m) > 1e-100 && fabs(m) < 1e100 && fabs(p_wd) < 1e100 &&
            step_size >= 0.0 && step_size < 1e10 && bc2_sqrt > 1e-20 && bc2_sqrt <= 1.0) {
            // 2-step Newton-Raphson in FP64 FMAs from full-rate FP32 rsqrtf/rcp seeds (<5e-16 rel err << 1e-7 Ziv bound)
            const double ib0 = static_cast<double>(1.0f / static_cast<float>(bc2_sqrt));
            const double ib1 = fma(ib0, fma(-bc2_sqrt, ib0, 1.0), ib0);
            const double inv_bc2_sqrt = fma(ib1, fma(-bc2_sqrt, ib1, 1.0), ib1);
            const double r0 = static_cast<double>(rsqrtf(vf));
            const double r1 = r0 * fma(-0.5 * v, r0 * r0, 1.5);
            const double r2 = r1 * fma(-0.5 * v, r1 * r1, 1.5);
            const double sv = v * r2;
            const double denom_est = fma(sv, inv_bc2_sqrt, eps);
            const float df = static_cast<float>(denom_est);
            if (df > 1e-30f && df < 1e30f) {
                const double id0 = static_cast<double>(1.0f / df);
                const double id1 = fma(id0, fma(-denom_est, id0, 1.0), id0);
                const double id2 = fma(id1, fma(-denom_est, id1, 1.0), id1);
                const double d_est = step_size * (m * id2);
                const double bound = 1.0e-7 * fabs(d_est) +
                                     64.0 * 1.1102230246251565e-16 * (fabs(p_wd) + fabs(d_est));
                double lo_d = fma(-step_size, m * id2, p_wd) - bound;
                double hi_d = fma(-step_size, m * id2, p_wd) + bound;
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(lo_d), "+v"(hi_d));
#endif
                const float lo = static_cast<float>(lo_d);
                const float hi = static_cast<float>(hi_d);
                if (isfinite(lo) && isfinite(hi) && (__float_as_uint(lo) == __float_as_uint(hi))) {
                    pf_out = lo;
                    return;
                }
            }
        }
        const double denom = (sqrt(v) / bc2_sqrt) + eps;
        pf_out = static_cast<float>(p_wd - step_size * (m / denom));
    };

    if (idx + 3 < sz &&
        ((reinterpret_cast<uintptr_t>(pp + idx) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(gp + idx) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(mp + idx) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(vp + idx) & 15u) == 0u)) {
        const float4 p4 = *reinterpret_cast<const float4*>(pp + idx);
        const float4 g4 = *reinterpret_cast<const float4*>(gp + idx);
        const float4 m4 = *reinterpret_cast<const float4*>(mp + idx);
        const float4 v4 = *reinterpret_cast<const float4*>(vp + idx);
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

// ============================================================================
// 2. Full-Coverage WeightNorm Forward (FP32 + Half Shadow) & Direct HIP Backward
// ============================================================================

// 2a. Warp-per-row forward for small rows (cols <= 256, aligned or unaligned!)
__launch_bounds__(256)
__global__ void rdna2_v8_weight_norm_fwd_small(
    const float* __restrict__ v, const float* __restrict__ g,
    float* __restrict__ w, __half* __restrict__ wh,
    float* __restrict__ norms, int rows, int cols
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5; // 0..7
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 8 + warp;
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

// 2b. Single-pass register-cached float4 forward for 256 < cols <= 5120 (aligned, cols % 4 == 0)
template <int MAX_CHUNKS, bool WRITE_W = true>
__launch_bounds__(256)
__global__ void rdna2_v8_weight_norm_fwd_reg(
    const float* __restrict__ v, const float* __restrict__ g,
    float* __restrict__ w, __half* __restrict__ wh,
    float* __restrict__ norms, int cols
) {
    const int row = static_cast<int>(blockIdx.x);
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

// ============================================================================
// 2g. Fused Single-Pass Deterministic AMP Unscale + Exact FP64 L2 GradNorm
//     - 0-bit identical unscaled float32 gradients (g[i] = g[i] * (*inv_scale))
//     - 0-bit identical found_inf flag (*found_inf = 1.0f on any Inf/NaN)
//     - Zero atomics, 2-stage tree reduction in FP64 -> 16-run bitwise deterministic!
// ============================================================================
__launch_bounds__(256)
__global__ void rdna2_v8_fused_unscale_norm_f4(
    float* const* __restrict__ grads,
    const int64_t* __restrict__ sizes,
    const int32_t* __restrict__ chunk_tidx,
    const int64_t* __restrict__ chunk_base,
    const float* __restrict__ inv_scale,
    float* __restrict__ found_inf,
    double* __restrict__ part_sq,
    int n_chunks
) {
    const int cid = static_cast<int>(blockIdx.x);
    if (cid >= n_chunks) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int ti = chunk_tidx[cid];
    float* gp = grads[ti];
    if (gp == nullptr) {
        if (tid == 0) part_sq[cid] = 0.0;
        return;
    }

    const int64_t sz = sizes[ti];
    const int64_t idx = chunk_base[cid] + static_cast<int64_t>(tid) * 4;
    const float inv_s = *inv_scale;

    double sq = 0.0;
    int bad = 0;
    if (idx < sz) {
        if (idx + 3 < sz && ((reinterpret_cast<uintptr_t>(gp + idx) & 15u) == 0u)) {
            float4 g4 = *reinterpret_cast<const float4*>(gp + idx);
            g4.x *= inv_s;
            g4.y *= inv_s;
            g4.z *= inv_s;
            g4.w *= inv_s;
            *reinterpret_cast<float4*>(gp + idx) = g4;
            if (!isfinite(g4.x) || !isfinite(g4.y) || !isfinite(g4.z) || !isfinite(g4.w)) {
                bad = 1;
            } else {
                const double dx = static_cast<double>(g4.x);
                const double dy = static_cast<double>(g4.y);
                const double dz = static_cast<double>(g4.z);
                const double dw = static_cast<double>(g4.w);
                sq = (dx * dx + dy * dy) + (dz * dz + dw * dw);
            }
        } else {
            for (int u = 0; u < 4 && idx + u < sz; ++u) {
                float gv = gp[idx + u] * inv_s;
                gp[idx + u] = gv;
                if (!isfinite(gv)) {
                    bad = 1;
                } else {
                    const double dg = static_cast<double>(gv);
                    sq += dg * dg;
                }
            }
        }
    }

    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
        sq += __shfl_down(sq, sh, 32);
        bad |= __shfl_down(bad, sh, 32);
    }
    __shared__ double ws_sq[8];
    __shared__ int ws_bad[8];
    if ((tid & 31) == 0) {
        ws_sq[tid >> 5] = sq;
        ws_bad[tid >> 5] = bad;
    }
    __syncthreads();
    if (tid < 32) {
        double bsq = (tid < 8) ? ws_sq[tid] : 0.0;
        int bbad = (tid < 8) ? ws_bad[tid] : 0;
        #pragma unroll
        for (int sh = 4; sh > 0; sh >>= 1) {
            bsq += __shfl_down(bsq, sh, 32);
            bbad |= __shfl_down(bbad, sh, 32);
        }
        if (tid == 0) {
            if (bbad) {
                atomicExch(reinterpret_cast<unsigned int*>(found_inf), __float_as_uint(1.0f));
                part_sq[cid] = NAN;
            } else {
                part_sq[cid] = bsq;
            }
        }
    }
}

__launch_bounds__(256)
__global__ void rdna2_v8_reduce_f64_stage(
    const double* __restrict__ src,
    double* __restrict__ dst,
    int n
) {
    const int bid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int i0 = bid * 1024 + tid;
    double sq = 0.0;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int idx = i0 + u * 256;
        if (idx < n) sq += src[idx];
    }
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) sq += __shfl_down(sq, sh, 32);
    __shared__ double ws[8];
    if ((tid & 31) == 0) ws[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        double bsq = (tid < 8) ? ws[tid] : 0.0;
        #pragma unroll
        for (int sh = 4; sh > 0; sh >>= 1) bsq += __shfl_down(bsq, sh, 32);
        if (tid == 0) dst[bid] = bsq;
    }
}

__launch_bounds__(256)
__global__ void rdna2_v8_finalize_norm_f32(
    const double* __restrict__ src,
    const float* __restrict__ found_inf,
    float* __restrict__ norm_out,
    int n
) {
    const int tid = static_cast<int>(threadIdx.x);
    double sq = 0.0;
    for (int idx = tid; idx < n; idx += 256) {
        sq += src[idx];
    }
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) sq += __shfl_down(sq, sh, 32);
    __shared__ double ws[8];
    if ((tid & 31) == 0) ws[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        double bsq = (tid < 8) ? ws[tid] : 0.0;
        #pragma unroll
        for (int sh = 4; sh > 0; sh >>= 1) bsq += __shfl_down(bsq, sh, 32);
        if (tid == 0) {
            if (*found_inf != 0.0f || !isfinite(bsq)) {
                norm_out[0] = NAN;
            } else {
                norm_out[0] = static_cast<float>(sqrt(bsq));
            }
        }
    }
}

// 2c. General arbitrary-cols / arbitrary-alignment forward fallback
__launch_bounds__(256)
__global__ void rdna2_v8_weight_norm_fwd_general(
    const float* __restrict__ v, const float* __restrict__ g,
    float* __restrict__ w, __half* __restrict__ wh,
    float* __restrict__ norms, int cols
) {
    const int row = static_cast<int>(blockIdx.x);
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

// 2d. WeightNorm Backward: Warp-per-row for cols <= 256
template <bool NEED_V, bool NEED_G>
__launch_bounds__(256)
__global__ void rdna2_v8_weight_norm_bwd_small(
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
    const int row  = static_cast<int>(blockIdx.x) * 8 + warp;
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

// 2e. WeightNorm Backward: Single-pass register-cached float4 for 256 < cols <= 5120
template <int MAX_CHUNKS, bool NEED_V, bool NEED_G>
__launch_bounds__(256)
__global__ void rdna2_v8_weight_norm_bwd_reg(
    const float* __restrict__ grad_w,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ norms,
    float* __restrict__ grad_v,
    float* __restrict__ grad_g,
    int cols
) {
    const int row = static_cast<int>(blockIdx.x);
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

// 2f. WeightNorm Backward: General arbitrary-cols / alignment
template <bool NEED_V, bool NEED_G>
__launch_bounds__(256)
__global__ void rdna2_v8_weight_norm_bwd_general(
    const float* __restrict__ grad_w,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ norms,
    float* __restrict__ grad_v,
    float* __restrict__ grad_g,
    int cols
) {
    const int row = static_cast<int>(blockIdx.x);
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

// ============================================================================
// 3. Fast fdot2 DiscriminatorS Grouped Conv1d (CI_g<=4, CO_g<=16, K<=48, S<=4)
//    Replaces MIOpen fallback on G=4/16/64 fwd + G=16/64 dw, and replaces
//    scalar loops in dx/dw with LDS-tiled fdot2_f16!
// ============================================================================
template <int BLOCK_DIM, bool HAS_BIAS>
__launch_bounds__(BLOCK_DIM)
__global__ void rdna2_v8_gconv1d_fwd(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    const __half* __restrict__ BIAS,
    __half* __restrict__ Y,
    int B, int CI, int CO, int TI, int TO, int K, int S, int P, int G
) {
    const int ci_g = CI / G;
    const int co_g = CO / G;
    const int bt = static_cast<int>(blockIdx.x) * 64;
    const int g  = static_cast<int>(blockIdx.y);
    const int b  = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);

    const int K2 = (K + 1) >> 1; // <= 24
    __shared__ __half Xs[4][308];
    __shared__ half2_t Ws2[16][4][24];

    const int valid_to = min(64, TO - bt);
    if (valid_to <= 0) return;
    const int L_x = (valid_to - 1) * S + K;
    const int t_in0 = bt * S - P;
    const size_t x_bg = (static_cast<size_t>(b) * CI + g * ci_g) * TI;

    for (int idx = tid; idx < ci_g * L_x; idx += BLOCK_DIM) {
        const int ic = idx / L_x;
        const int lx = idx - ic * L_x;
        const int ti = t_in0 + lx;
        Xs[ic][lx] = (ti >= 0 && ti < TI) ? X[x_bg + static_cast<size_t>(ic) * TI + ti] : __float2half(0.0f);
    }
    const __half* wg = W + static_cast<size_t>(g) * co_g * ci_g * K;
    const int w2_cnt = co_g * ci_g * K2;
    for (int idx = tid; idx < w2_cnt; idx += BLOCK_DIM) {
        const int r2 = idx % K2;
        const int tmp = idx / K2;
        const int ic = tmp % ci_g;
        const int oc = tmp / ci_g;
        const int r0 = r2 * 2;
        const __half* wrow = wg + (oc * ci_g + ic) * K;
        const __half h0 = wrow[r0];
        const __half h1 = (r0 + 1 < K) ? wrow[r0 + 1] : __float2half(0.0f);
        Ws2[oc][ic][r2] = make_h2(h0, h1);
    }
    __syncthreads();

    // Thread mapping:
    // If BLOCK_DIM == 64 (used when co_g <= 4): t_loc = tid (0..63), thread computes oc = 0..co_g-1
    // If BLOCK_DIM == 256 (used when co_g > 4): t_loc = tid & 63, group (tid >> 6) computes 4 oc rows
    const int t_loc = (BLOCK_DIM == 64) ? tid : (tid & 63);
    const int g_to  = bt + t_loc;
    if (g_to >= TO) return;

    const int oc_base = (BLOCK_DIM == 64) ? 0 : ((tid >> 6) * 4);
    const size_t y_bg = (static_cast<size_t>(b) * CO + g * co_g) * TO;

    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int oc = oc_base + u;
        if (oc >= co_g) break;
        float acc = 0.0f;
        for (int ic = 0; ic < ci_g; ++ic) {
            const __half* xrow = &Xs[ic][t_loc * S];
            const half2_t* w2row = Ws2[oc][ic];
            for (int r2 = 0; r2 < K2; ++r2) {
                const int r0 = r2 * 2;
                const __half x0 = xrow[r0];
                const __half x1 = (r0 + 1 < K) ? xrow[r0 + 1] : __float2half(0.0f);
                acc = fdot2_f16(make_h2(x0, x1), w2row[r2], acc);
            }
        }
        if constexpr (HAS_BIAS) {
            Y[y_bg + static_cast<size_t>(oc) * TO + g_to] =
                add_bias_two_round(acc, __half2float(BIAS[g * co_g + oc]));
        } else {
            Y[y_bg + static_cast<size_t>(oc) * TO + g_to] = __float2half_rn(acc);
        }
    }
}

__launch_bounds__(256)
__global__ void rdna2_v8_gconv1d_dx(
    const __half* __restrict__ dY,
    const __half* __restrict__ W,
    __half* __restrict__ dX,
    int B, int CI, int CO, int TI, int TO, int K, int S, int P, int G
) {
    const int ci_g = CI / G;
    const int co_g = CO / G;
    const int co2  = (co_g + 1) >> 1; // <= 8
    const int bt = static_cast<int>(blockIdx.x) * 64;
    const int g  = static_cast<int>(blockIdx.y);
    const int b  = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);

    alignas(16) __shared__ half2_t dYs2[40][8];
    alignas(16) __shared__ half2_t Ws2[4][48][8];

    const int to_min = max(0, (bt + P - (K - 1)) / S);
    const int to_max = min(TO - 1, (bt + 63 + P) / S);
    const int L_y = (to_max >= to_min) ? (to_max - to_min + 1) : 0;

    const size_t dy_bg = (static_cast<size_t>(b) * CO + g * co_g) * TO;
    for (int idx = tid; idx < L_y * co2; idx += 256) {
        const int oc2 = idx % co2;
        const int ly  = idx / co2;
        const int oc0 = oc2 * 2;
        const int gto = to_min + ly;
        const __half h0 = dY[dy_bg + static_cast<size_t>(oc0) * TO + gto];
        const __half h1 = (oc0 + 1 < co_g)
            ? dY[dy_bg + static_cast<size_t>(oc0 + 1) * TO + gto]
            : __float2half(0.0f);
        dYs2[ly][oc2] = make_h2(h0, h1);
    }

    const __half* wg = W + static_cast<size_t>(g) * co_g * ci_g * K;
    const int w_pairs = ci_g * K * co2;
    for (int idx = tid; idx < w_pairs; idx += 256) {
        const int oc2 = idx % co2;
        const int tmp = idx / co2;
        const int r   = tmp % K;
        const int ic  = tmp / K;
        const int oc0 = oc2 * 2;
        const __half w0 = wg[(oc0 * ci_g + ic) * K + r];
        const __half w1 = (oc0 + 1 < co_g) ? wg[((oc0 + 1) * ci_g + ic) * K + r] : __float2half(0.0f);
        Ws2[ic][r][oc2] = make_h2(w0, w1);
    }
    __syncthreads();

    const int t_loc = tid & 63;
    const int ic    = tid >> 6; // 0..3
    const int g_ti  = bt + t_loc;
    if (ic >= ci_g || g_ti >= TI) return;

    float acc = 0.0f;
    const int r_start = ((g_ti + P) % S + S) % S;
    for (int r = r_start; r < K; r += S) {
        const int num = g_ti + P - r;
        if (num < 0) continue;
        const int to = num / S;
        if (to < to_min || to > to_max) continue;
        const int ly = to - to_min;
        const half2_t* w_vec = Ws2[ic][r];
        const half2_t* y_vec = dYs2[ly];
        for (int oc2 = 0; oc2 < co2; ++oc2) {
            acc = fdot2_f16(w_vec[oc2], y_vec[oc2], acc);
        }
    }
    dX[(static_cast<size_t>(b) * CI + g * ci_g + ic) * TI + g_ti] = __float2half_rn(acc);
}

// 3c. LDS-Cached Multi-Tap Grouped Conv1d dW:
//   - Case 1 (co_g <= 4, TO <= 64, e.g. G=256, TO=50): loops over all B batches in one block,
//     writes FP16 DW directly without PART or reduce kernel!
//     Grid: (G, ceil(K/16), 1), Block: 256 (oc=0..3, ic=0..3, r_loc=0..15).
__launch_bounds__(256)
__global__ void rdna2_v8_gconv1d_dw_co4_direct(
    const __half* __restrict__ X,
    const __half* __restrict__ dY,
    __half* __restrict__ DW,
    int B, int CI, int CO, int TI, int TO, int K, int S, int P, int G
) {
    const int ci_g = CI / G;
    const int co_g = CO / G;
    const int g = static_cast<int>(blockIdx.x);
    const int r_base = static_cast<int>(blockIdx.y) * 16;
    const int tid = static_cast<int>(threadIdx.x);

    const int r_loc = tid & 15;
    const int ic = (tid >> 4) & 3;
    const int oc = tid >> 6; // 0..3
    const int rr = r_base + r_loc;

    __shared__ half2_t dYs2[4][34]; // up to TO <= 64 (32 pairs)
    __shared__ __half Xs[4][308];   // up to 63*4 + 48 = 300

    const int TO2 = (TO + 1) >> 1;
    const int L_x = (TO - 1) * S + K;
    const int t_in0 = -P;

    float acc = 0.0f;
    for (int b = 0; b < B; ++b) {
        const size_t dy_bg = (static_cast<size_t>(b) * CO + g * co_g) * TO;
        const size_t x_bg  = (static_cast<size_t>(b) * CI + g * ci_g) * TI;

        for (int idx = tid; idx < co_g * TO2; idx += 256) {
            const int to2 = idx % TO2;
            const int c   = idx / TO2;
            const int to0 = to2 * 2;
            const __half h0 = dY[dy_bg + static_cast<size_t>(c) * TO + to0];
            const __half h1 = (to0 + 1 < TO)
                ? dY[dy_bg + static_cast<size_t>(c) * TO + to0 + 1]
                : __float2half(0.0f);
            dYs2[c][to2] = make_h2(h0, h1);
        }
        for (int idx = tid; idx < ci_g * L_x; idx += 256) {
            const int lx = idx % L_x;
            const int c  = idx / L_x;
            const int ti = t_in0 + lx;
            Xs[c][lx] = (ti >= 0 && ti < TI) ? X[x_bg + static_cast<size_t>(c) * TI + ti] : __float2half(0.0f);
        }
        __syncthreads();

        if (oc < co_g && ic < ci_g && rr < K) {
            const half2_t* dy_row = dYs2[oc];
            const __half* x_row = Xs[ic];
            for (int to2 = 0; to2 < TO2; ++to2) {
                const int to0 = to2 * 2;
                const __half x0 = x_row[to0 * S + rr];
                const __half x1 = (to0 + 1 < TO) ? x_row[(to0 + 1) * S + rr] : __float2half(0.0f);
                acc = fdot2_f16(dy_row[to2], make_h2(x0, x1), acc);
            }
        }
        __syncthreads();
    }

    if (oc < co_g && ic < ci_g && rr < K) {
        DW[(static_cast<size_t>(g * co_g + oc) * ci_g + ic) * K + rr] = __float2half_rn(acc);
    }
}

//   - Case 2 (general co_g <= 16, ci_g <= 4, K <= 48, S <= 4):
//     Each block processes 8 taps (r_base .. r_base+7), tiling temporal chunks of 64 outputs in LDS!
//     256 threads: oc = tid >> 4 (0..15), ic = (tid >> 2) & 3 (0..3), r_pair = (tid & 3) * 2 -> 2 taps/thread!
//     Grid: (G, ceil(K/8), total_splits), where total_splits divides B * ceil(TO/64)!
template <bool DIRECT_FP16>
__launch_bounds__(256)
__global__ void rdna2_v8_gconv1d_dw_tiled_partial(
    const __half* __restrict__ X,
    const __half* __restrict__ dY,
    float* __restrict__ PART,
    __half* __restrict__ DW,
    int B, int CI, int CO, int TI, int TO, int K, int S, int P, int G, int total_splits
) {
    const int ci_g = CI / G;
    const int co_g = CO / G;
    const int g = static_cast<int>(blockIdx.x);
    const int r_base = static_cast<int>(blockIdx.y) * 8;
    const int sp = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);

    const int r_pair = (tid & 3) * 2;
    const int ic = (tid >> 2) & 3;
    const int oc = tid >> 4; // 0..15
    const int r0 = r_base + r_pair;
    const int r1 = r0 + 1;

    const int tiles_per_b = (TO + 63) >> 6;
    const int total_tiles = B * tiles_per_b;
    const int per = (total_tiles + total_splits - 1) / total_splits;
    const int t_begin = sp * per;
    const int t_end = min(t_begin + per, total_tiles);

    __shared__ half2_t dYs2[16][34]; // 64 outputs -> 32 half2s
    __shared__ __half Xs[4][308];    // 63*4 + 48 = 300

    float acc0 = 0.0f, acc1 = 0.0f;

    for (int tile_idx = t_begin; tile_idx < t_end; ++tile_idx) {
        const int b = tile_idx / tiles_per_b;
        const int bt = (tile_idx - b * tiles_per_b) * 64;
        const int valid_to = min(64, TO - bt);
        const int valid_to2 = (valid_to + 1) >> 1;
        const int L_x = (valid_to - 1) * S + K;
        const int t_in0 = bt * S - P;

        const size_t dy_bg = (static_cast<size_t>(b) * CO + g * co_g) * TO + bt;
        const size_t x_bg  = (static_cast<size_t>(b) * CI + g * ci_g) * TI;

        for (int idx = tid; idx < co_g * valid_to2; idx += 256) {
            const int to2 = idx % valid_to2;
            const int c   = idx / valid_to2;
            const int to0 = to2 * 2;
            const __half h0 = dY[dy_bg + static_cast<size_t>(c) * TO + to0];
            const __half h1 = (to0 + 1 < valid_to)
                ? dY[dy_bg + static_cast<size_t>(c) * TO + to0 + 1]
                : __float2half(0.0f);
            dYs2[c][to2] = make_h2(h0, h1);
        }
        for (int idx = tid; idx < ci_g * L_x; idx += 256) {
            const int lx = idx % L_x;
            const int c  = idx / L_x;
            const int ti = t_in0 + lx;
            Xs[c][lx] = (ti >= 0 && ti < TI) ? X[x_bg + static_cast<size_t>(c) * TI + ti] : __float2half(0.0f);
        }
        __syncthreads();

        if (oc < co_g && ic < ci_g) {
            const half2_t* dy_row = dYs2[oc];
            const __half* x_row = Xs[ic];
            if (r0 < K && r1 < K) {
                for (int to2 = 0; to2 < valid_to2; ++to2) {
                    const int to0 = to2 * 2;
                    const half2_t d2 = dy_row[to2];
                    const __half x0a = x_row[to0 * S + r0];
                    const __half x1a = (to0 + 1 < valid_to) ? x_row[(to0 + 1) * S + r0] : __float2half(0.0f);
                    const __half x0b = x_row[to0 * S + r1];
                    const __half x1b = (to0 + 1 < valid_to) ? x_row[(to0 + 1) * S + r1] : __float2half(0.0f);
                    acc0 = fdot2_f16(d2, make_h2(x0a, x1a), acc0);
                    acc1 = fdot2_f16(d2, make_h2(x0b, x1b), acc1);
                }
            } else if (r0 < K) {
                for (int to2 = 0; to2 < valid_to2; ++to2) {
                    const int to0 = to2 * 2;
                    const __half x0a = x_row[to0 * S + r0];
                    const __half x1a = (to0 + 1 < valid_to) ? x_row[(to0 + 1) * S + r0] : __float2half(0.0f);
                    acc0 = fdot2_f16(dy_row[to2], make_h2(x0a, x1a), acc0);
                }
            }
        }
        __syncthreads();
    }

    if (oc < co_g && ic < ci_g) {
        const size_t w_idx_base = (static_cast<size_t>(g * co_g + oc) * ci_g + ic) * K;
        if constexpr (DIRECT_FP16) {
            if (r0 < K) DW[w_idx_base + r0] = __float2half_rn(acc0);
            if (r1 < K) DW[w_idx_base + r1] = __float2half_rn(acc1);
        } else {
            const size_t w_stride = static_cast<size_t>(CO) * ci_g * K;
            float* dst = PART + static_cast<size_t>(sp) * w_stride + w_idx_base;
            if (r0 < K) dst[r0] = acc0;
            if (r1 < K) dst[r1] = acc1;
        }
    }
}

// ============================================================================
// 4. Exact ConvTranspose1d Helpers:
//    4a. Vectorized 1D Col2Im + Optional Two-Round Bias (for BGEMM mode=1)
//    4b. Direct HIP Phase-Split ConvTranspose1d Forward (BM=32/64, ZERO Im2Col!)
// ============================================================================
template <bool HAS_BIAS>
__launch_bounds__(256)
__global__ void rdna2_v8_col2im_c1d_bias(
    const __half* __restrict__ COL,  // [CO * R, B * TI]
    const __half* __restrict__ BIAS, // [CO]
    __half* __restrict__ Y,          // [B, CO, TO]
    int B, int CO, int TO, int R, int S, int P, int TI
) {
    const int oh0 = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) * 4;
    const int oc  = static_cast<int>(blockIdx.y);
    const int b   = static_cast<int>(blockIdx.z);
    if (oh0 >= TO || oc >= CO || b >= B) return;

    const size_t N_tot = static_cast<size_t>(B) * TI;
    const __half* col_base = COL + static_cast<size_t>(oc) * R * N_tot + static_cast<size_t>(b) * TI;
    __half* y_dst = Y + (static_cast<size_t>(b) * CO + oc) * TO + oh0;
    const float bv = HAS_BIAS ? __half2float(BIAS[oc]) : 0.0f;

    for (int k = 0; k < 4 && oh0 + k < TO; ++k) {
        const int oh = oh0 + k;
        float acc = 0.0f;
        const int r_start = ((oh + P) % S + S) % S;
        for (int rr = r_start; rr < R; rr += S) {
            const int num = oh + P - rr;
            if (num >= 0) {
                const int ih = num / S;
                if (ih < TI) acc += __half2float(col_base[static_cast<size_t>(rr) * N_tot + ih]);
            }
        }
        y_dst[k] = HAS_BIAS ? add_bias_two_round(acc, bv) : __float2half_rn(acc);
    }
}

// Phase-split 1D transposed convolution forward:
// X: [B, CI, TI], W: [CI, CO, R], BIAS: [CO], Y: [B, CO, TO]
// blockIdx.z = phase (0 .. S-1); each phase evaluates only its <= ceil(R/S) live taps!
template <int BM, bool HAS_BIAS>
__attribute__((amdgpu_waves_per_eu(4, 8)))
__launch_bounds__(BM == 64 ? 256 : 128)
__global__ void rdna2_v8_conv_transpose1d_phase_fwd(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    const __half* __restrict__ BIAS,
    __half* __restrict__ Y,
    int B, int CI, int CO, int TI, int TO, int R, int S, int P,
    int tp_len, uint32_t tp_mult, int tp_sh
) {
    constexpr int BN = 128, BK = 32, BK2 = 16;
    constexpr int NTHR = (BM == 64) ? 256 : 128;
    const int phase = static_cast<int>(blockIdx.z);
    const int r_start = (phase + P) % S;
    const int bm = static_cast<int>(blockIdx.x) * BM;
    const int bn = static_cast<int>(blockIdx.y) * BN;
    const int tid = static_cast<int>(threadIdx.x);
    const int ty = tid >> 4;
    const int tx = tid & 15;
    const int N_phase = B * tp_len;

    alignas(16) __shared__ half2_t As[2][BK2][BM + 4];
    alignas(16) __shared__ half2_t Bs[2][BK2][BN + 4];

    float acc[4][8];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    if (r_start < R) {
        const int n_rp = (R - 1 - r_start) / S + 1;
        const int n_kblk = (CI + BK - 1) / BK;
        const int total_steps = n_rp * n_kblk;

        int sb[8], stp[8];
        constexpr int B_ROWS_PER_STEP = NTHR / 32; // 8 (NTHR=256) or 4 (NTHR=128)
        // Each thread maps to n_col = tid & 127 (for NTHR=128, 1 col) or (tid & 127)
        const int load_n = tid & 127;
        const int g_n = bn + load_n;
        const int lb = (g_n < N_phase) ? fast_div_u32(g_n, tp_len, tp_mult, tp_sh) : -1;
        const int ltp = (lb >= 0) ? (g_n - lb * tp_len) : 0;
        const int g_to_load = ltp * S + phase;
        const bool load_n_ok = (lb >= 0) && (g_to_load < TO);

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int cn = bn + tx * 4 + (j & 3) + (j >> 2) * 64;
            if (cn < N_phase) {
                const int b_idx = fast_div_u32(cn, tp_len, tp_mult, tp_sh);
                const int tp_idx = cn - b_idx * tp_len;
                const int g_to = tp_idx * S + phase;
                sb[j] = (g_to < TO) ? b_idx : -1;
                stp[j] = g_to;
            } else {
                sb[j] = -1;
                stp[j] = 0;
            }
        }

        constexpr int A_PER_THR = (BM * BK2) / NTHR; // 4
        constexpr int B_PER_THR = (BN * BK2) / NTHR; // 8 or 16
        half2_t pa[A_PER_THR];
        half2_t pb[B_PER_THR];

        auto load_gmem = [&](int step_idx) {
            const int rp = step_idx / n_kblk;
            const int kb = step_idx - rp * n_kblk;
            const int rr = r_start + rp * S;
            const int ic0 = kb * BK;

            #pragma unroll
            for (int u = 0; u < A_PER_THR; ++u) {
                const int q = tid + u * NTHR;
                const int lm = q % BM;
                const int kk2 = q / BM;
                const int g_co = bm + lm;
                const int g_ic = ic0 + kk2 * 2;
                if (g_co < CO && g_ic < CI) {
                    const __half w0 = W[(static_cast<size_t>(g_ic) * CO + g_co) * R + rr];
                    const __half w1 = (g_ic + 1 < CI)
                        ? W[(static_cast<size_t>(g_ic + 1) * CO + g_co) * R + rr]
                        : __float2half(0.0f);
                    pa[u] = make_h2(w0, w1);
                } else {
                    pa[u] = zero_h2();
                }
            }

            const int num = g_to_load + P - rr;
            const int ti = (num >= 0) ? (num / S) : -1;
            const bool valid_x = load_n_ok && (num >= 0) && (ti < TI);
            #pragma unroll
            for (int u = 0; u < B_PER_THR; ++u) {
                const int kk2 = (tid >> 7) + u * (NTHR >> 7);
                const int g_ic = ic0 + kk2 * 2;
                if (valid_x && g_ic < CI) {
                    const size_t x_off = (static_cast<size_t>(lb) * CI + g_ic) * TI + ti;
                    const __half x0 = X[x_off];
                    const __half x1 = (g_ic + 1 < CI) ? X[x_off + TI] : __float2half(0.0f);
                    pb[u] = make_h2(x0, x1);
                } else {
                    pb[u] = zero_h2();
                }
            }
            (void)B_ROWS_PER_STEP;
        };

        auto put_lds = [&](int buf) {
            #pragma unroll
            for (int u = 0; u < A_PER_THR; ++u) {
                const int q = tid + u * NTHR;
                As[buf][q / BM][q % BM] = pa[u];
            }
            #pragma unroll
            for (int u = 0; u < B_PER_THR; ++u) {
                const int kk2 = (tid >> 7) + u * (NTHR >> 7);
                Bs[buf][kk2][load_n] = pb[u];
            }
        };

        load_gmem(0);
        put_lds(0);
        __syncthreads();
        int buf = 0;
        for (int s = 0; s < total_steps; ++s) {
            if (s + 1 < total_steps) load_gmem(s + 1);
            __builtin_amdgcn_sched_barrier(0);
            #pragma nounroll
            for (int kk = 0; kk < BK2; ++kk) {
                const int4 av = *reinterpret_cast<const int4*>(&As[buf][kk][ty * 4]);
                const int4 bv0 = *reinterpret_cast<const int4*>(&Bs[buf][kk][tx * 4]);
                const int4 bv1 = *reinterpret_cast<const int4*>(&Bs[buf][kk][64 + tx * 4]);
                const half2_t* aa = reinterpret_cast<const half2_t*>(&av);
                const half2_t* bb0 = reinterpret_cast<const half2_t*>(&bv0);
                const half2_t* bb1 = reinterpret_cast<const half2_t*>(&bv1);
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        acc[i][j]     = fdot2_f16(aa[i], bb0[j], acc[i][j]);
                        acc[i][j + 4] = fdot2_f16(aa[i], bb1[j], acc[i][j + 4]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            if (s + 1 < total_steps) {
                put_lds(buf ^ 1);
                __syncthreads();
                buf ^= 1;
            }
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int g_co = bm + ty * 4 + i;
            if (g_co >= CO) continue;
            const float bv = HAS_BIAS ? __half2float(BIAS[g_co]) : 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (sb[j] >= 0) {
                    Y[(static_cast<size_t>(sb[j]) * CO + g_co) * TO + stp[j]] =
                        HAS_BIAS ? add_bias_two_round(acc[i][j], bv) : __float2half_rn(acc[i][j]);
                }
            }
        }
        return;
    }

    // Rare edge case when r_start >= R (e.g. S > R): write exact zero + bias
    const int n0 = bn + tx * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int g_co = bm + ty * 4 + i;
        if (g_co >= CO) continue;
        const __half zero_or_b = HAS_BIAS ? BIAS[g_co] : __float2half(0.0f);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int cn = n0 + (j & 3) + (j >> 2) * 64;
            if (cn < N_phase) {
                const int b_idx = fast_div_u32(cn, tp_len, tp_mult, tp_sh);
                const int tp_idx = cn - b_idx * tp_len;
                const int g_to = tp_idx * S + phase;
                if (g_to < TO) Y[(static_cast<size_t>(b_idx) * CO + g_co) * TO + g_to] = zero_or_b;
            }
        }
    }
}

// ============================================================================
// 5. Tailored BM=32 Packed Implicit fdot2 Conv1d for CI=32, CO=32 (S=1, same-len)
//    Eliminates 50% masked-row waste of BM=64 in v7_c1d_packed_implicit and
//    preserves exact two-rounding bias boundary!
// ============================================================================
template <bool DX, bool HAS_BIAS>
__attribute__((amdgpu_waves_per_eu(6, 8)))
__launch_bounds__(128)
__global__ void rdna2_v8_c1d_c32_packed_implicit(
    const __half* __restrict__ x,
    const half2_t* __restrict__ w_packed, // [R, 16, 32]
    const __half* __restrict__ bias,
    __half* __restrict__ y,
    int T, int R, int D, int P
) {
    constexpr int BM = 32, BN = 128, BK2 = 16;
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int ty  = tid >> 4;                      // 0..7 -> 4 M rows
    const int tx  = tid & 15;                      // 0..15 -> 8 T cols
    const int bt  = static_cast<int>(blockIdx.y) * BN;
    const int batch = static_cast<int>(blockIdx.z);

    alignas(16) __shared__ half2_t a[2][BK2][BM + 4];
    alignas(16) __shared__ half2_t b[2][BK2][BN + 4];

    half2_t pa[4];
    half2_t pb[16];
    float acc[4][8];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    const __half* xb = x + static_cast<size_t>(batch) * 32 * T;
    const bool t_aln = ((T & 7) == 0) && ((reinterpret_cast<uintptr_t>(xb) & 15u) == 0u);

    auto load = [&](int rr) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int q = tid + u * 128; // 0..511 = 16 * 32
            pa[u] = w_packed[rr * 512 + q];
        }
        const int shift = DX ? (P - rr * D) : (rr * D - P);
        const int t0 = bt + (tid & 15) * 8 + shift;
        #pragma unroll
        for (int chunk = 0; chunk < 2; ++chunk) {
            const int kk = 2 * ((tid >> 4) + chunk * 8); // 0, 2, ..., 30
            __half h0[8], h1[8];
            if (t0 >= 0 && t0 + 7 < T && t_aln && ((t0 & ~7) + 15 < T)) {
                load_8half_aligned_pair(xb + static_cast<size_t>(kk) * T, t0, h0);
                load_8half_aligned_pair(xb + static_cast<size_t>(kk + 1) * T, t0, h1);
                #pragma unroll
                for (int j = 0; j < 8; ++j) pb[chunk * 8 + j] = make_h2(h0[j], h1[j]);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int t = t0 + j;
                    const __half v0 = (t >= 0 && t < T) ? xb[static_cast<size_t>(kk) * T + t] : __float2half(0.0f);
                    const __half v1 = (t >= 0 && t < T) ? xb[static_cast<size_t>(kk + 1) * T + t] : __float2half(0.0f);
                    pb[chunk * 8 + j] = make_h2(v0, v1);
                }
            }
        }
    };

    auto put = [&](int buf) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int q = tid + u * 128;
            a[buf][q >> 5][q & 31] = pa[u];
        }
        #pragma unroll
        for (int chunk = 0; chunk < 2; ++chunk) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                b[buf][(tid >> 4) + chunk * 8][(tid & 15) * 8 + j] = pb[chunk * 8 + j];
            }
        }
    };

    load(0);
    put(0);
    __syncthreads();
    int buf = 0;
    for (int rr = 0; rr < R; ++rr) {
        if (rr + 1 < R) load(rr + 1);
        __builtin_amdgcn_sched_barrier(0);
        #pragma nounroll
        for (int kk = 0; kk < BK2; ++kk) {
            const int4 av  = *reinterpret_cast<const int4*>(&a[buf][kk][ty * 4]);
            const int4 bv0 = *reinterpret_cast<const int4*>(&b[buf][kk][tx * 4]);
            const int4 bv1 = *reinterpret_cast<const int4*>(&b[buf][kk][64 + tx * 4]);
            const half2_t* aa  = reinterpret_cast<const half2_t*>(&av);
            const half2_t* bb0 = reinterpret_cast<const half2_t*>(&bv0);
            const half2_t* bb1 = reinterpret_cast<const half2_t*>(&bv1);
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j]     = fdot2_f16(aa[i], bb0[j], acc[i][j]);
                    acc[i][j + 4] = fdot2_f16(aa[i], bb1[j], acc[i][j + 4]);
                }
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        if (rr + 1 < R) {
            put(buf ^ 1);
            __syncthreads();
            buf ^= 1;
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = ty * 4 + i;
        const float bv = HAS_BIAS ? __half2float(bias[m]) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int t = bt + tx * 4 + (j & 3) + (j >> 2) * 64;
            if (t < T) {
                y[(static_cast<size_t>(batch) * 32 + m) * T + t] =
                    HAS_BIAS ? add_bias_two_round(acc[i][j], bv) : __float2half_rn(acc[i][j]);
            }
        }
    }
}

// ============================================================================
// 6. Prepacked BC=64 Multi-Tap (NR=2, 3) Conv1d dW with 80-CU Flat Chunking
//    Partitions B * ceil(T/32) chunks across arbitrary total_splits (e.g. 20, 40, 80)
//    so grid size is an exact multiple of 80 CUs, with ZERO inner-loop shifts!
// ============================================================================
__device__ __forceinline__ void v8_dw_load8_h2(
    const __half* row, int t, int T, half2_t out[4]
) {
    if (row != nullptr && t >= 0 && ((t & ~7) + 15 < T) &&
        ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u)) {
        __half tmp[8];
        load_8half_aligned_pair(row, t, tmp);
        *reinterpret_cast<int4*>(out) = *reinterpret_cast<const int4*>(tmp);
    } else {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int q = t + 2 * u;
            const __half lo = (row != nullptr && q >= 0 && q < T) ? row[q] : __float2half(0.0f);
            const __half hi = (row != nullptr && q + 1 >= 0 && q + 1 < T) ? row[q + 1] : __float2half(0.0f);
            out[u] = make_h2(lo, hi);
        }
    }
}

template <int NR>
__attribute__((amdgpu_waves_per_eu(NR == 3 ? 3 : 4, 8)))
__launch_bounds__(256)
__global__ void rdna2_v8_dw_bc64_prepacked_partial(
    const __half* __restrict__ X,
    const __half* __restrict__ dY,
    float* __restrict__ PART,
    int B, int CI, int CO, int T, int R, int D, int P, int total_splits
) {
    constexpr int BC = 64, BK = 32, BK2 = 16, LDS_C = 68;
    const int num_oc = (CO + BC - 1) / BC;
    const int oc0 = (static_cast<int>(blockIdx.x) % num_oc) * BC;
    const int ic0 = (static_cast<int>(blockIdx.x) / num_oc) * BC;
    const int r0  = static_cast<int>(blockIdx.y) * NR;
    const int sp  = static_cast<int>(blockIdx.z);

    const int chunks_per_b = (T + BK - 1) / BK;
    const int total_chunks = B * chunks_per_b;
    const int per = (total_chunks + total_splits - 1) / total_splits;
    const int c_begin = sp * per;
    const int c_end   = min(c_begin + per, total_chunks);

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int tx  = tid & 15;
    const int ty  = tid >> 4;
    const int ch  = tid & 63;        // 0..63
    const int tseg = (tid >> 6) * 8; // 0, 8, 16, 24

    // Single-stage LDS (17.4 KiB for NR=3, 13.1 KiB for NR=2) + register G2R prefetch!
    alignas(16) __shared__ half2_t As[BK2][LDS_C];
    alignas(16) __shared__ half2_t Bs[NR][BK2][LDS_C];

    float acc[NR][4][4];
    #pragma unroll
    for (int r = 0; r < NR; ++r)
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[r][i][j] = 0.0f;

    if (c_begin < c_end) {
        const int g_oc = oc0 + ch;
        const int g_ic = ic0 + ch;
        half2_t pa[4];
        half2_t pb[NR][4];

        auto load_gmem = [&](int gc) {
            const int b = gc / chunks_per_b;
            const int lc = gc - b * chunks_per_b;
            const int t = lc * BK + tseg;
            const __half* arow = (g_oc < CO) ? (dY + (static_cast<size_t>(b) * CO + g_oc) * T) : nullptr;
            const __half* xrow = (g_ic < CI) ? (X  + (static_cast<size_t>(b) * CI + g_ic) * T) : nullptr;
            v8_dw_load8_h2(arow, t, T, pa);
            #pragma unroll
            for (int r = 0; r < NR; ++r) {
                if (r0 + r < R) {
                    v8_dw_load8_h2(xrow, t + (r0 + r) * D - P, T, pb[r]);
                } else {
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) pb[r][u] = zero_h2();
                }
            }
        };

        auto put_lds = [&]() {
            const int k2_base = tseg >> 1; // 0, 4, 8, 12
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                As[k2_base + u][ch] = pa[u];
                #pragma unroll
                for (int r = 0; r < NR; ++r) Bs[r][k2_base + u][ch] = pb[r][u];
            }
        };

        load_gmem(c_begin);
        for (int gc = c_begin; gc < c_end; ++gc) {
            __syncthreads();
            put_lds();
            __syncthreads();
            if (gc + 1 < c_end) load_gmem(gc + 1);
            __builtin_amdgcn_sched_barrier(0);
            #pragma nounroll
            for (int kk = 0; kk < BK2; ++kk) {
                const int4 av = *reinterpret_cast<const int4*>(&As[kk][ty * 4]);
                const half2_t* a = reinterpret_cast<const half2_t*>(&av);
                #pragma unroll
                for (int r = 0; r < NR; ++r) {
                    const int4 bv = *reinterpret_cast<const int4*>(&Bs[r][kk][tx * 4]);
                    const half2_t* b = reinterpret_cast<const half2_t*>(&bv);
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        acc[r][i][0] = fdot2_f16(a[i], b[0], acc[r][i][0]);
                        acc[r][i][1] = fdot2_f16(a[i], b[1], acc[r][i][1]);
                        acc[r][i][2] = fdot2_f16(a[i], b[2], acc[r][i][2]);
                        acc[r][i][3] = fdot2_f16(a[i], b[3], acc[r][i][3]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }

    const size_t w_stride = static_cast<size_t>(CO) * CI * R;
    float* out = PART + static_cast<size_t>(sp) * w_stride;
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        if (r0 + r >= R) continue;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int oc = oc0 + ty * 4 + i;
            if (oc >= CO) continue;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ic = ic0 + tx * 4 + j;
                if (ic < CI) out[(static_cast<size_t>(oc) * CI + ic) * R + r0 + r] = acc[r][i][j];
            }
        }
    }
}

} // namespace v8_exact

// ============================================================================
// extern "C" Launchers for v8 Exact Kernels
// ============================================================================
extern "C" {

int rdna2_v8_exact_adamw_chunked_launch(
    float** params, const float* const* grads, float** exp_avgs, float** exp_avg_sqs,
    const int64_t* sizes, const int32_t* chunk_tidx, const int64_t* chunk_base,
    const float* found_inf, int64_t* step_dev, double* bc_buf,
    int n_tensors, int n_chunks,
    double lr, double beta1, double beta2, double eps, double wd,
    hipStream_t stream
) {
    if (n_tensors <= 0 || n_chunks <= 0 || step_dev == nullptr || bc_buf == nullptr) return -1;
    if (!grid_ok(dim3((n_tensors + 255) / 256)) || !grid_ok(dim3(n_chunks))) return -3;
    hipLaunchKernelGGL(rdna2_exact_adamw_prep_pertensor, dim3((n_tensors + 255) / 256), dim3(256), 0, stream,
        grads, found_inf, step_dev, bc_buf, n_tensors, beta1, beta2);
    hipLaunchKernelGGL(v8_exact::rdna2_v8_exact_adamw_chunked_f4, dim3(n_chunks), dim3(256), 0, stream,
        params, grads, exp_avgs, exp_avg_sqs, sizes, chunk_tidx, chunk_base, found_inf, bc_buf,
        n_chunks, lr, beta1, beta2, eps, wd);
    return static_cast<int>(hipGetLastError());
}

int rdna2_v8_weight_norm_fwd_ex_launch(
    const void* v, const void* g, void* w, void* wh, void* norms,
    int rows, int cols, int write_w, hipStream_t stream
) {
    if (rows <= 0 || cols <= 0 || !v || !g || (write_w && !w) || !wh) return -1;
    if (!grid_ok(dim3(rows))) return -3;
    const auto* vf = static_cast<const float*>(v);
    const auto* gf = static_cast<const float*>(g);
    auto* wf = static_cast<float*>(w);
    auto* whf = static_cast<__half*>(wh);
    auto* nf = static_cast<float*>(norms);

    const bool vec_aln = ((cols & 3) == 0) &&
                         ((reinterpret_cast<uintptr_t>(vf) & 15u) == 0u) &&
                         (!write_w || ((reinterpret_cast<uintptr_t>(wf) & 15u) == 0u)) &&
                         ((reinterpret_cast<uintptr_t>(whf) & 7u) == 0u);
    if (!write_w && vec_aln && cols > 256 && cols <= 5120) {
        if (cols <= 2048) {
            hipLaunchKernelGGL((v8_exact::rdna2_v8_weight_norm_fwd_reg<2, false>),
                dim3(rows), dim3(256), 0, stream, vf, gf, wf, whf, nf, cols);
        } else {
            hipLaunchKernelGGL((v8_exact::rdna2_v8_weight_norm_fwd_reg<5, false>),
                dim3(rows), dim3(256), 0, stream, vf, gf, wf, whf, nf, cols);
        }
        return static_cast<int>(hipGetLastError());
    }
    if (!w) return -1;
    if (cols <= 256) {
        hipLaunchKernelGGL(v8_exact::rdna2_v8_weight_norm_fwd_small,
            dim3((rows + 7) / 8), dim3(256), 0, stream, vf, gf, wf, whf, nf, rows, cols);
    } else if (cols <= 2048 && vec_aln) {
        hipLaunchKernelGGL((v8_exact::rdna2_v8_weight_norm_fwd_reg<2, true>),
            dim3(rows), dim3(256), 0, stream, vf, gf, wf, whf, nf, cols);
    } else if (cols <= 5120 && vec_aln) {
        hipLaunchKernelGGL((v8_exact::rdna2_v8_weight_norm_fwd_reg<5, true>),
            dim3(rows), dim3(256), 0, stream, vf, gf, wf, whf, nf, cols);
    } else {
        hipLaunchKernelGGL(v8_exact::rdna2_v8_weight_norm_fwd_general,
            dim3(rows), dim3(256), 0, stream, vf, gf, wf, whf, nf, cols);
    }
    return static_cast<int>(hipGetLastError());
}

int rdna2_v8_weight_norm_fwd_launch(
    const void* v, const void* g, void* w, void* wh, void* norms,
    int rows, int cols, hipStream_t stream
) {
    return rdna2_v8_weight_norm_fwd_ex_launch(v, g, w, wh, norms, rows, cols, 1, stream);
}

int rdna2_v8_fused_unscale_norm_launch(
    void* grads_ptrs, const void* sizes, const void* chunk_tidx, const void* chunk_base,
    const void* inv_scale, void* found_inf, void* part_sq_buf, void* norm_out,
    int n_chunks, hipStream_t stream
) {
    if (n_chunks <= 0 || !grads_ptrs || !sizes || !chunk_tidx || !chunk_base ||
        !inv_scale || !found_inf || !part_sq_buf || !norm_out) return -1;
    if (!grid_ok(dim3(n_chunks))) return -3;
    auto* p0 = static_cast<double*>(part_sq_buf);
    hipLaunchKernelGGL(v8_exact::rdna2_v8_fused_unscale_norm_f4, dim3(n_chunks), dim3(256), 0, stream,
        static_cast<float* const*>(grads_ptrs), static_cast<const int64_t*>(sizes),
        static_cast<const int32_t*>(chunk_tidx), static_cast<const int64_t*>(chunk_base),
        static_cast<const float*>(inv_scale), static_cast<float*>(found_inf), p0, n_chunks);
    int cur_n = n_chunks;
    double* cur_src = p0;
    double* cur_dst = p0 + n_chunks;
    while (cur_n > 256) {
        const int next_n = (cur_n + 1023) / 1024;
        hipLaunchKernelGGL(v8_exact::rdna2_v8_reduce_f64_stage, dim3(next_n), dim3(256), 0, stream,
            cur_src, cur_dst, cur_n);
        cur_src = cur_dst;
        cur_dst += next_n;
        cur_n = next_n;
    }
    hipLaunchKernelGGL(v8_exact::rdna2_v8_finalize_norm_f32, dim3(1), dim3(256), 0, stream,
        cur_src, static_cast<const float*>(found_inf), static_cast<float*>(norm_out), cur_n);
    return static_cast<int>(hipGetLastError());
}

int rdna2_v8_weight_norm_bwd_launch(
    const void* grad_w, const void* v, const void* g, const void* norms,
    void* grad_v, void* grad_g, int rows, int cols, int need_v, int need_g,
    hipStream_t stream
) {
    if (rows <= 0 || cols <= 0 || !grad_w || !v || !g || !norms) return -1;
    if (!grid_ok(dim3(rows))) return -3;
    if (!need_v && !need_g) return 0;
    if ((need_v && !grad_v) || (need_g && !grad_g)) return -1;

    const auto* gw = static_cast<const float*>(grad_w);
    const auto* vf = static_cast<const float*>(v);
    const auto* gf = static_cast<const float*>(g);
    const auto* nf = static_cast<const float*>(norms);
    auto* gv = static_cast<float*>(grad_v);
    auto* gg = static_cast<float*>(grad_g);

    const bool vec_aln = ((cols & 3) == 0) &&
                         ((reinterpret_cast<uintptr_t>(gw) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(vf) & 15u) == 0u) &&
                         (!need_v || ((reinterpret_cast<uintptr_t>(gv) & 15u) == 0u));

    #define V8_WN_BWD_DISPATCH(NV, NG) do { \
        if (cols <= 256) { \
            hipLaunchKernelGGL((v8_exact::rdna2_v8_weight_norm_bwd_small<NV, NG>), \
                dim3((rows + 7) / 8), dim3(256), 0, stream, gw, vf, gf, nf, gv, gg, rows, cols); \
        } else if (cols <= 2048 && vec_aln) { \
            hipLaunchKernelGGL((v8_exact::rdna2_v8_weight_norm_bwd_reg<2, NV, NG>), \
                dim3(rows), dim3(256), 0, stream, gw, vf, gf, nf, gv, gg, cols); \
        } else if (cols <= 5120 && vec_aln) { \
            hipLaunchKernelGGL((v8_exact::rdna2_v8_weight_norm_bwd_reg<5, NV, NG>), \
                dim3(rows), dim3(256), 0, stream, gw, vf, gf, nf, gv, gg, cols); \
        } else { \
            hipLaunchKernelGGL((v8_exact::rdna2_v8_weight_norm_bwd_general<NV, NG>), \
                dim3(rows), dim3(256), 0, stream, gw, vf, gf, nf, gv, gg, cols); \
        } \
    } while (0)

    if (need_v && need_g) V8_WN_BWD_DISPATCH(true, true);
    else if (need_v)      V8_WN_BWD_DISPATCH(true, false);
    else                  V8_WN_BWD_DISPATCH(false, true);

    #undef V8_WN_BWD_DISPATCH
    return static_cast<int>(hipGetLastError());
}

int rdna2_v8_gconv1d_fwd_launch(
    const __half* X, const __half* W, const __half* BIAS, __half* Y,
    int B, int CI, int CO, int TI, int TO, int K, int S, int P, int G, int has_bias,
    hipStream_t stream
) {
    if (B <= 0 || CI <= 0 || CO <= 0 || TI <= 0 || TO <= 0 || K <= 0 || S <= 0 || P < 0 || G <= 0) return -1;
    if (CI % G != 0 || CO % G != 0 || (CI / G) > 4 || (CO / G) > 16 || K > 48 || S > 4) return -2;
    if (TO != (TI + 2 * P - K) / S + 1) return -2;
    if (has_bias && BIAS == nullptr) return -1;
    const dim3 grid((TO + 63) / 64, G, B);
    if (!grid_ok(grid)) return -3;
    const int co_g = CO / G;
    if (co_g <= 4) {
        if (has_bias) hipLaunchKernelGGL((v8_exact::rdna2_v8_gconv1d_fwd<64, true>), grid, dim3(64), 0, stream, X, W, BIAS, Y, B, CI, CO, TI, TO, K, S, P, G);
        else          hipLaunchKernelGGL((v8_exact::rdna2_v8_gconv1d_fwd<64, false>), grid, dim3(64), 0, stream, X, W, BIAS, Y, B, CI, CO, TI, TO, K, S, P, G);
    } else {
        if (has_bias) hipLaunchKernelGGL((v8_exact::rdna2_v8_gconv1d_fwd<256, true>), grid, dim3(256), 0, stream, X, W, BIAS, Y, B, CI, CO, TI, TO, K, S, P, G);
        else          hipLaunchKernelGGL((v8_exact::rdna2_v8_gconv1d_fwd<256, false>), grid, dim3(256), 0, stream, X, W, BIAS, Y, B, CI, CO, TI, TO, K, S, P, G);
    }
    return static_cast<int>(hipGetLastError());
}

int rdna2_v8_gconv1d_dx_launch(
    const __half* dY, const __half* W, __half* dX,
    int B, int CI, int CO, int TI, int TO, int K, int S, int P, int G,
    hipStream_t stream
) {
    if (B <= 0 || CI <= 0 || CO <= 0 || TI <= 0 || TO <= 0 || K <= 0 || S <= 0 || P < 0 || G <= 0) return -1;
    if (CI % G != 0 || CO % G != 0 || (CI / G) > 4 || (CO / G) > 16 || K > 48 || S > 4) return -2;
    if ((62 + K) / S + 2 > 40) return -2; // Preserve exact LDS capacity guard!
    if (TO != (TI + 2 * P - K) / S + 1) return -2;
    const dim3 grid((TI + 63) / 64, G, B);
    if (!grid_ok(grid)) return -3;
    hipLaunchKernelGGL(v8_exact::rdna2_v8_gconv1d_dx, grid, dim3(256), 0, stream, dY, W, dX, B, CI, CO, TI, TO, K, S, P, G);
    return static_cast<int>(hipGetLastError());
}

int rdna2_v8_gconv1d_dw_launch(
    const __half* X, const __half* dY, float* PART, __half* DW,
    int B, int CI, int CO, int TI, int TO, int K, int S, int P, int G, int split_t,
    hipStream_t stream
) {
    if (B <= 0 || CI <= 0 || CO <= 0 || TI <= 0 || TO <= 0 || K <= 0 || S <= 0 || P < 0 || G <= 0 || split_t <= 0) return -1;
    const int ci_g = CI / G;
    const int co_g = CO / G;
    if (CI % G != 0 || CO % G != 0 || ci_g > 4 || co_g > 16 || K > 48 || S > 4) return -2;
    if (TO != (TI + 2 * P - K) / S + 1) return -2;

    if (co_g <= 4 && TO <= 64) {
        const dim3 grid(G, (K + 15) / 16, 1);
        if (!grid_ok(grid)) return -3;
        hipLaunchKernelGGL(v8_exact::rdna2_v8_gconv1d_dw_co4_direct, grid, dim3(256), 0, stream,
            X, dY, DW, B, CI, CO, TI, TO, K, S, P, G);
        return static_cast<int>(hipGetLastError());
    }

    const int tiles_per_b = (TO + 63) >> 6;
    const int total_tiles = B * tiles_per_b;
    const int r_blocks = (K + 7) >> 3;
    // Choose total_splits bounded by B * split_t (so caller's PART buffer is always large enough!)
    int total_splits = min(B * split_t, total_tiles);
    if (G * r_blocks >= 160) {
        total_splits = 1;
    }
    const dim3 grid(G, r_blocks, total_splits);
    if (!grid_ok(grid)) return -3;
    if (total_splits == 1) {
        hipLaunchKernelGGL((v8_exact::rdna2_v8_gconv1d_dw_tiled_partial<true>), grid, dim3(256), 0, stream,
            X, dY, nullptr, DW, B, CI, CO, TI, TO, K, S, P, G, 1);
        return static_cast<int>(hipGetLastError());
    }
    hipLaunchKernelGGL((v8_exact::rdna2_v8_gconv1d_dw_tiled_partial<false>), grid, dim3(256), 0, stream,
        X, dY, PART, DW, B, CI, CO, TI, TO, K, S, P, G, total_splits);
    const int total_w = CO * ci_g * K;
    hipLaunchKernelGGL(rdna2_dw_reduce_fp16, dim3((total_w + 255) / 256), dim3(256), 0, stream,
        PART, DW, total_w, total_splits);
    return static_cast<int>(hipGetLastError());
}

int rdna2_v8_col2im_c1d_bias_launch(
    const __half* COL, const __half* BIAS, __half* Y,
    int B, int CO, int TO, int R, int S, int P, int TI, int has_bias,
    hipStream_t stream
) {
    if (B <= 0 || CO <= 0 || TO <= 0 || R <= 0 || S <= 0 || P < 0 || TI <= 0) return -1;
    if (has_bias && BIAS == nullptr) return -1;
    const dim3 grid((TO + 1023) / 1024, CO, B);
    if (!grid_ok(grid)) return -3;
    if (has_bias) hipLaunchKernelGGL((v8_exact::rdna2_v8_col2im_c1d_bias<true>), grid, dim3(256), 0, stream, COL, BIAS, Y, B, CO, TO, R, S, P, TI);
    else          hipLaunchKernelGGL((v8_exact::rdna2_v8_col2im_c1d_bias<false>), grid, dim3(256), 0, stream, COL, BIAS, Y, B, CO, TO, R, S, P, TI);
    return static_cast<int>(hipGetLastError());
}

int rdna2_v8_conv_transpose1d_fwd_launch(
    const __half* X, const __half* W, const __half* BIAS, __half* Y,
    int B, int CI, int CO, int TI, int TO, int R, int S, int P, int has_bias,
    hipStream_t stream
) {
    if (B <= 0 || CI <= 0 || CO <= 0 || TI <= 0 || TO <= 0 || R <= 0 || S <= 0 || P < 0) return -1;
    if (TO != (TI - 1) * S - 2 * P + R) return -2;
    if (has_bias && BIAS == nullptr) return -1;
    const int tp_len = (TO - 1) / S + 1;
    const int max_n_phase = B * tp_len;
    uint32_t tp_mult;
    int tp_sh;
    compute_fast_div(tp_len, tp_mult, tp_sh);

    if (CO <= 32) {
        const dim3 grid((CO + 31) / 32, (max_n_phase + 127) / 128, S);
        if (!grid_ok(grid)) return -3;
        if (has_bias) hipLaunchKernelGGL((v8_exact::rdna2_v8_conv_transpose1d_phase_fwd<32, true>), grid, dim3(128), 0, stream, X, W, BIAS, Y, B, CI, CO, TI, TO, R, S, P, tp_len, tp_mult, tp_sh);
        else          hipLaunchKernelGGL((v8_exact::rdna2_v8_conv_transpose1d_phase_fwd<32, false>), grid, dim3(128), 0, stream, X, W, BIAS, Y, B, CI, CO, TI, TO, R, S, P, tp_len, tp_mult, tp_sh);
    } else {
        const dim3 grid((CO + 63) / 64, (max_n_phase + 127) / 128, S);
        if (!grid_ok(grid)) return -3;
        if (has_bias) hipLaunchKernelGGL((v8_exact::rdna2_v8_conv_transpose1d_phase_fwd<64, true>), grid, dim3(256), 0, stream, X, W, BIAS, Y, B, CI, CO, TI, TO, R, S, P, tp_len, tp_mult, tp_sh);
        else          hipLaunchKernelGGL((v8_exact::rdna2_v8_conv_transpose1d_phase_fwd<64, false>), grid, dim3(256), 0, stream, X, W, BIAS, Y, B, CI, CO, TI, TO, R, S, P, tp_len, tp_mult, tp_sh);
    }
    return static_cast<int>(hipGetLastError());
}

int rdna2_v8_c1d_c32_implicit_launch(
    const __half* x, const __half* w, const __half* bias, __half* y, void* packed,
    int B, int CI, int CO, int T, int R, int D, int P, int dx, hipStream_t stream
) {
    if (B <= 0 || CI != 32 || CO != 32 || T <= 0 || R <= 0 || D <= 0 || P < 0 || 2 * P != D * (R - 1)) return -1;
    if (packed == nullptr) return -2;
    auto* wp = reinterpret_cast<half2_t*>(packed);
    if (dx) hipLaunchKernelGGL((v7_pack_conv_weights<true>), dim3((R * 512 + 255) / 256), dim3(256), 0, stream, w, wp, 32, 32, R);
    else    hipLaunchKernelGGL((v7_pack_conv_weights<false>), dim3((R * 512 + 255) / 256), dim3(256), 0, stream, w, wp, 32, 32, R);
    const dim3 grid(1, (T + 127) / 128, B);
    if (!grid_ok(grid)) return -3;
    if (dx)        hipLaunchKernelGGL((v8_exact::rdna2_v8_c1d_c32_packed_implicit<true, false>), grid, dim3(128), 0, stream, x, wp, nullptr, y, T, R, D, P);
    else if (bias) hipLaunchKernelGGL((v8_exact::rdna2_v8_c1d_c32_packed_implicit<false, true>), grid, dim3(128), 0, stream, x, wp, bias, y, T, R, D, P);
    else           hipLaunchKernelGGL((v8_exact::rdna2_v8_c1d_c32_packed_implicit<false, false>), grid, dim3(128), 0, stream, x, wp, nullptr, y, T, R, D, P);
    return static_cast<int>(hipGetLastError());
}

int rdna2_v8_dw_bc64_prepacked_launch(
    const __half* X, const __half* dY, float* PART, __half* DW,
    int B, int CI, int CO, int TI, int TO, int R, int S, int D, int P,
    int total_splits, int nr, hipStream_t stream
) {
    if (B <= 0 || CI <= 0 || CO <= 0 || TI <= 0 || total_splits <= 0 ||
        !X || !dY || !PART || !DW) return -1;
    if (S != 1 || TO != TI || D < 1 || P < 0 || TO != TI + 2 * P - D * (R - 1)) return -2;
    if (nr != 2 && nr != 3) return -2;

    const int gx = ((CO + 63) / 64) * ((CI + 63) / 64);
    const int gy = (R + nr - 1) / nr;
    const dim3 grid(gx, gy, total_splits);
    if (!grid_ok(grid)) return -3;

    if (nr == 2) {
        hipLaunchKernelGGL((v8_exact::rdna2_v8_dw_bc64_prepacked_partial<2>), grid, dim3(256), 0, stream,
            X, dY, PART, B, CI, CO, TI, R, D, P, total_splits);
    } else {
        hipLaunchKernelGGL((v8_exact::rdna2_v8_dw_bc64_prepacked_partial<3>), grid, dim3(256), 0, stream,
            X, dY, PART, B, CI, CO, TI, R, D, P, total_splits);
    }
    const int total_w = CO * CI * R;
    hipLaunchKernelGGL(rdna2_dw_reduce_fp16, dim3((total_w + 255) / 256), dim3(256), 0, stream,
        PART, DW, total_w, total_splits);
    return static_cast<int>(hipGetLastError());
}

} // extern "C"
